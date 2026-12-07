"""Benchmark of the overlap definitions of the network preselection.

Runs :func:`m4opt._cli._preselection.preselect` (the code used by
``m4opt schedule-network``) on toy and real candidate grids, without
observability constraints, and scores each preselection with the hole
diagnostics of :func:`coverage_diagnostics`.

Score, at fixed ``max_fields``:

- E = P_union / P_union(greedy, w = 0)
- C = P_union / (P_union + reachable hole mass)
- S = E * C

Usage::

    python benchmarks/overlap/bench.py run --tag baseline --split tune
    python benchmarks/overlap/bench.py summary results/baseline_tune.csv
"""

import argparse
import itertools
import os
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

HERE = Path(__file__).parent
SKYMAPS = Path(os.environ.get("M4OPT_SKYMAPS", HERE.parents[2] / "skymaps"))
CACHE = HERE / "cache"
RESULTS = HERE / "results"

SPLITS = {
    "tune": [
        "bayestar.multiorder.fits",
        "Bilby.offline0.multiorder.fits",
        "fake_gaussian_30.fits",
        "GBM261121A.fits",
        "glg_healpix_all_bn261013582.fit",
    ],
    "val": [
        "Bilby.multiorder.fits",
        "s251108fi.fits",
        "2026-11-18T01-50-37_283.41000_56.90000_10.38000.fits",
        "GBM261204B.fit",
        "GRB261201a.fit",
        "fermi_261118.fit",
    ],
}

# Toy missions: square FoV, widths 1 : 1.7 : 3.1, sinusoidal grid of step k * width.
TOY_WIDTHS = {"s": 2.0, "m": 3.4, "l": 6.2}  # deg
TOY_BUDGET = {"s": 30, "m": 15, "l": 6}
TOY_K = (1.0, 1.1, 1.2)
TOY_ROT = 4

FAMILIES = {
    # name: (budget per mission at B1, closure radius in deg)
    "toy": (TOY_BUDGET, 1.0),
    "rubin_ztf": ({"rubin": 30, "ztf": 10}, 1.75),
    "tarot": ({"tca": 20, "tch": 20, "tre": 8, "tnc": 8}, 0.925),
}

# Configurations: (label, variant, overlap_weight). "tile" = independent top-N.
REFERENCE = [("greedy0", "old", 0.0), ("tile", "tile", 0.0)]
BASELINES = [(f"old_w{w}", "old", w) for w in (0.25, 0.5, 0.75, 1.0)] + [
    (f"current_w{w}", "current", w) for w in (0.25, 0.5, 0.75, 1.0)
]


def load_map(name, nside):
    from astropy_healpix import HEALPix  # noqa: F401
    from ligo.skymap.bayestar import rasterize
    from ligo.skymap.io import read_sky_map

    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"map_{name}_{nside}.npy"
    if f.exists():
        return np.load(f)
    level = int(np.log2(nside))
    prob = np.asarray(rasterize(read_sky_map(SKYMAPS / name, moc=True), level)["PROB"])
    prob = prob / prob.sum()
    np.save(f, prob)
    return prob


def rotation(seed):
    if seed == 0:
        return np.eye(3)
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q *= np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def grids(family, k, rot):
    """Mission name -> (fov, SkyCoord grid)."""
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    from regions import RectangleSkyRegion

    from m4opt import missions, skygrid

    if family == "toy":
        R = rotation(rot)
        out = {}
        for name, width in TOY_WIDTHS.items():
            g = skygrid.sinusoidal((k * width * u.deg) ** 2)
            xyz = R @ g.cartesian.xyz.value
            g = SkyCoord(*xyz, representation_type="cartesian").spherical
            g = SkyCoord(g.lon, g.lat)
            fov = RectangleSkyRegion(
                SkyCoord(0 * u.deg, 0 * u.deg), width * u.deg, width * u.deg
            )
            out[name] = (fov, g)
        return out
    if family == "rubin_ztf":
        return {n: (getattr(missions, n).fov, getattr(missions, n).skygrid) for n in ("rubin", "ztf")}
    if family == "tarot":
        out = {}
        for n in ("tca", "tch", "tre", "tnc"):
            m = getattr(missions, n)
            sg = m.skygrid
            g = sg.get("gwemopt", sg["sinusoidal"]) if isinstance(sg, dict) else sg
            out[n] = (m.fov, g)
        return out
    raise ValueError(family)


def case_footprints(mapname, family, k, rot, nside, prob):
    """Candidate footprints, restricted to fields touching the 99.9% region."""
    from astropy import units as u
    from astropy.coordinates import ICRS
    from astropy_healpix import HEALPix

    from m4opt.fov import footprint_healpix

    key = f"fp_{mapname}_{family}_{k}_{rot}_{nside}.npz"
    f = CACHE / key
    if f.exists():
        d = np.load(f)
        out = {}
        for n in d["names"]:
            pix, off = d[f"{n}_pix"], d[f"{n}_off"]
            out[str(n)] = [pix[a:b] for a, b in itertools.pairwise(off)]
        return out
    order = np.argsort(prob)[::-1]
    region = np.zeros(len(prob), bool)
    region[order[: np.searchsorted(np.cumsum(prob[order]), 0.999) + 1]] = True
    hpx = HEALPix(nside, frame=ICRS(), order="nested")
    out = {}
    for name, (fov, g) in grids(family, k, rot).items():
        from astropy.coordinates import SkyCoord

        g = g.unmasked[~g.mask]
        g = SkyCoord(g.ra, g.dec)
        # cheap prefilter on centres: within 10 deg of the region
        lon, lat = hpx.healpix_to_lonlat(np.flatnonzero(region))
        reg = SkyCoord(lon, lat)
        sep = g.match_to_catalog_sky(reg)[1]
        g = g[sep < 10 * u.deg]
        fps = footprint_healpix(hpx, fov, g, np.zeros(len(g)) * u.deg)
        out[name] = [np.asarray(fp, dtype=np.int64) for fp in fps if region[fp].any()]
    save = {"names": np.array(list(out))}
    for n, fl in out.items():
        save[f"{n}_pix"] = np.concatenate(fl) if fl else np.zeros(0, np.int64)
        save[f"{n}_off"] = np.concatenate([[0], np.cumsum([len(fp) for fp in fl])])
    np.savez(f, **save)
    return out


def tile_select(prob, fps, max_fields):
    out = {}
    for n, fl in fps.items():
        mass = np.array([prob[fp].sum() for fp in fl])
        out[n] = sorted(np.argsort(-mass, kind="stable")[: max_fields[n]].tolist())
    return out


def cases(split, families, nside, budgets=(1, 2), toy_k=TOY_K, toy_rot=range(TOY_ROT)):
    for mapname in SPLITS[split]:
        for family in families:
            ks = toy_k if family == "toy" else (0,)
            rots = toy_rot if family == "toy" else (0,)
            for k, rot, b in itertools.product(ks, rots, budgets):
                yield dict(map=mapname, family=family, k=k, rot=rot, budget=b, nside=nside)


def run_case(args):
    case, configs = args
    sys.path.insert(0, str(HERE.parents[1] / "src"))
    from m4opt._cli._preselection import coverage_diagnostics, preselect

    nside = case["nside"]
    prob = load_map(case["map"], nside)
    fps = case_footprints(case["map"], case["family"], case["k"], case["rot"], nside, prob)
    budget0, r_deg = FAMILIES[case["family"]]
    max_fields = {n: budget0[n] * case["budget"] for n in fps}
    pix_deg = np.sqrt(41252.96 / (12 * nside**2))
    r_px = max(1, int(round(r_deg / pix_deg)))
    rows = []
    for label, variant, w in configs:
        if variant == "tile":
            sel, info = tile_select(prob, fps, max_fields), {"runtime_s": 0.0, "new_mass": None}
        else:
            sel, info = preselect(prob, fps, max_fields, nside, w, variant=variant)
        d = coverage_diagnostics(prob, fps, sel, nside, r_px, info["new_mass"])
        dh = coverage_diagnostics(prob, fps, sel, nside, max(1, r_px // 2))
        rows.append(
            dict(
                **case,
                label=label,
                variant=variant,
                w=w,
                r_px=r_px,
                runtime_s=info["runtime_s"],
                p_union=d["p_union"],
                p_redundant=d["p_redundant"],
                hole_reach=d["hole_mass_reachable"],
                hole_struct=d["hole_mass_structural"],
                hole_worth=d.get("hole_mass_worth", np.nan),
                hole_reach_half=dh["hole_mass_reachable"],
                n_sel=sum(d["n_selected"].values()),
            )
        )
    return rows


def parse_configs(specs):
    out = []
    for s in specs:
        variant, ws = s.split(":") if ":" in s else (s, "0.25,0.5,0.75,1")
        for w in map(float, ws.split(",")):
            out.append((f"{variant}_w{w:g}", variant, w))
    return out


def main_run(a):
    import pandas as pd

    configs = list(REFERENCE)
    if a.baselines:
        configs += BASELINES
    configs += parse_configs(a.variants)
    todo = [
        (c, configs)
        for c in cases(a.split, a.families, a.nside, toy_k=a.k or TOY_K, toy_rot=a.rot or range(TOY_ROT))
    ]
    print(f"{len(todo)} cases x {len(configs)} configs", flush=True)
    rows = []
    with Pool(a.jobs) as pool:
        for i, r in enumerate(pool.imap_unordered(run_case, todo)):
            rows += r
            if (i + 1) % 10 == 0:
                print(f"  {i + 1}/{len(todo)}", flush=True)
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{a.tag}_{a.split}_n{a.nside}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(out)
    summary(out)


def scores(df):
    key = ["map", "family", "k", "rot", "budget", "nside"]
    ref = df[df.label == "greedy0"].set_index(key)["p_union"].rename("p0")
    df = df.join(ref, on=key)
    df["E"] = df.p_union / df.p0
    df["C"] = df.p_union / (df.p_union + df.hole_reach)
    df["C_half"] = df.p_union / (df.p_union + df.hole_reach_half)
    df["S"] = df.E * df.C
    df["red"] = df.p_redundant / df.p_union
    df["worth"] = df.hole_worth / df.p_union
    return df


def summary(path, against=None):
    import pandas as pd

    df = scores(pd.read_csv(path))
    pd.set_option("display.width", 200)
    for fam, g in df.groupby("family"):
        t = g.groupby("label").agg(
            E=("E", "mean"),
            E_min=("E", "min"),
            C=("C", "mean"),
            C_min=("C", "min"),
            C_half=("C_half", "mean"),
            S=("S", "mean"),
            S_std=("S", "std"),
            red=("red", "mean"),
            worth=("worth", "mean"),
            t_s=("runtime_s", "mean"),
        )
        print(f"\n== {fam}  ({g.groupby('label').size().iloc[0]} cases)")
        print(t.sort_values("S", ascending=False).round(4).to_string())
    if against:
        key = ["map", "family", "k", "rot", "budget", "nside"]
        piv = df.pivot_table(index=key, columns="label", values="S")
        for lab in piv.columns:
            if lab != against:
                win = (piv[lab] >= piv[against] - 1e-12).mean()
                print(f"win rate {lab} vs {against}: {win:.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--split", default="tune", choices=list(SPLITS))
    r.add_argument("--families", nargs="+", default=["toy"])
    r.add_argument("--nside", type=int, default=256)
    r.add_argument("--jobs", type=int, default=os.cpu_count())
    r.add_argument("--baselines", action="store_true")
    r.add_argument("--k", type=float, nargs="*", help="toy grid steps (default: all)")
    r.add_argument("--rot", type=int, nargs="*", help="toy rotations (default: all)")
    r.add_argument("--variants", nargs="*", default=[], help="variant[:w1,w2]")
    s = sub.add_parser("summary")
    s.add_argument("path")
    s.add_argument("--against")
    a = p.parse_args()
    if a.cmd == "run":
        main_run(a)
    else:
        summary(a.path, a.against)
