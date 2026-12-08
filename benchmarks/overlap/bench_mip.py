"""Does the preselection gain survive the MILP?

Runs ``m4opt schedule-network`` end to end (visibility, slews, CPLEX) for
several preselection variants and scores the *final* schedules: union
probability of the observed fields of all missions, and reachable holes
(closure, radius half the smallest field) w.r.t. the preselected candidates.

Usage::

    python benchmarks/overlap/bench_mip.py run --tag mip
    python benchmarks/overlap/bench_mip.py summary results/mip_val.csv
"""

import argparse
import itertools
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import bench

NSIDE = 256
CONFIGS = {
    # label: (variant or None for --preselection-method tile, overlap weight)
    "greedy0": ("old", 0.0),
    "current_w1": ("current", 1.0),
    "default_w1": ("default", 1.0),
    "tile": (None, 0.0),
}
NETWORKS = {
    "tarot": (
        '[default]\nskygrid = "sinusoidal"\n'
        "[tca]\nmax_fields = 20\n[tch]\nmax_fields = 20\n"
        "[tre]\nmax_fields = 8\n[tnc]\nmax_fields = 8\n"
    ),
    "ground": "[rubin]\nmax_fields = 30\n[ztf]\nmax_fields = 10\n",
}
REGIMES = {
    # loose: the MILP can observe almost every candidate; tight: it must choose
    "loose": ["--deadline", "6h", "--exptime-min", "60s", "--time-step", "10min"],
    "tight": ["--deadline", "3h", "--exptime-min", "600s", "--time-step", "10min"],
}


def child(variant, argv):
    """Entry point of the subprocess: patch the preselection variant, run CLI."""
    from variants import VARIANTS

    from m4opt._cli import app
    from m4opt._cli import schedule_network as sn

    dump = os.environ.get("MIP_DUMP")

    def patched(pix_prob, fps, *args, **kwargs):
        if dump:
            save = {"names": np.array(list(fps))}
            for n, fl in fps.items():
                save[f"{n}_pix"] = np.concatenate(fl) if fl else np.zeros(0, np.int64)
                save[f"{n}_off"] = np.concatenate(
                    [[0], np.cumsum([len(fp) for fp in fl])]
                )
            np.savez(dump, **save)
        return VARIANTS[variant if variant != "none" else "default"](
            pix_prob, fps, *args, **kwargs
        )

    sn.preselect = patched
    app(argv, standalone_mode=True)


def event_time(mapname, offset_h):
    from astropy.time import Time
    from ligo.skymap.io import read_sky_map

    meta = read_sky_map(bench.SKYMAPS / mapname, moc=True).meta
    t0 = (
        Time(meta["gps_time"], format="gps").utc
        if "gps_time" in meta
        else Time("2026-11-18T01:50:37")
    )
    return (t0 + offset_h * 3600 * __import__("astropy.units").units.s).utc.iso


def run_one(case):
    mapname, network, regime, label, timelimit, offset_h = case
    variant, w = CONFIGS[label]
    tmp = Path(tempfile.mkdtemp(prefix="mip_", dir=HERE / "cache"))
    (tmp / "cfg.toml").write_text(NETWORKS[network])
    argv = [
        "schedule-network",
        str(bench.SKYMAPS / mapname),
        str(tmp / "s"),
        "--network",
        network,
        "--config",
        str(tmp / "cfg.toml"),
        "--nside",
        str(NSIDE),
        "--visits",
        "1",
        "--no-appmag-dist",
        "--timelimit",
        timelimit,
        "--jobs",
        os.environ.get("MIP_JOBS", "4"),
        "--write-candidates",
        str(tmp / "c"),
        "--overlap-weight",
        str(w),
        "--event-time",
        event_time(mapname, offset_h),
        *REGIMES[regime],
    ]
    if variant is None:
        argv += ["--preselection-method", "tile"]
    cmd = [sys.executable, __file__, "child", variant or "none", "--", *argv]
    env = dict(os.environ, MIP_DUMP=str(tmp / "all.npz"))
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    row = {
        "map": mapname,
        "network": network,
        "regime": regime,
        "label": label,
        "offset_h": offset_h,
    }
    if proc.returncode != 0:
        row["error"] = (
            proc.stderr.strip().splitlines()[-1][:200] if proc.stderr else "?"
        )
        return row
    row.update(score(tmp, mapname))
    return row


def score(tmp, mapname):
    from astropy.table import QTable

    from m4opt._cli._preselection import coverage_diagnostics

    prob = bench.load_map(mapname, NSIDE)
    fps, observed, objective, status = {}, {}, None, None
    for npz in sorted(tmp.glob("c_*.npz")):
        name = npz.stem[2:]
        d = np.load(npz)
        off = d["footprint_offsets"]
        fps[name] = [d["footprint_pixels"][a:b] for a, b in itertools.pairwise(off)]
        t = QTable.read(tmp / f"s_{name}.ecsv")
        objective = t.meta.get("objective_value")
        status = t.meta.get("solution_status")
        ids = set(
            np.asarray(t["field_id"][t["action"] == "observe"]).astype(int).tolist()
        )
        observed[name] = [i for i, f in enumerate(d["field_id"]) if int(f) in ids]
    allf = {}
    if (tmp / "all.npz").exists():
        d = np.load(tmp / "all.npz")
        for n in d["names"]:
            pix, off = d[f"{n}_pix"], d[f"{n}_off"]
            allf[str(n)] = [pix[a:b] for a, b in itertools.pairwise(off)]
    widths = [np.sqrt(len(fp)) for fl in fps.values() for fp in fl]
    r = max(1, round(0.5 * min(widths))) if widths else 1
    pre = coverage_diagnostics(
        prob, fps, {n: list(range(len(f))) for n, f in fps.items()}, NSIDE, r
    )
    if allf:
        # map observed preselected fields into the full candidate set: same
        # footprints, so union over all observable candidates = reachability
        ref = {n: allf.get(n, []) + fps[n] for n in fps}
        fin = coverage_diagnostics(
            prob,
            ref,
            {n: [len(allf.get(n, [])) + i for i in observed[n]] for n in fps},
            NSIDE,
            r,
        )
    else:
        fin = coverage_diagnostics(prob, fps, observed, NSIDE, r)
    return {
        "objective": objective,
        "status": str(status),
        "r_px": r,
        "n_cand": sum(len(f) for f in fps.values()),
        "n_obs": sum(len(v) for v in observed.values()),
        "pre_union": pre["p_union"],
        "pre_holes": pre["hole_mass_reachable"],
        "p_union": fin["p_union"],
        "hole_reach": fin["hole_mass_reachable"],
        "p_redundant": fin["p_redundant"],
    }


def summary(path):
    import pandas as pd

    df = pd.read_csv(path)
    if "error" in df:
        bad = df[df["error"].notna()]
        if len(bad):
            print(
                f"{len(bad)} failed runs:\n",
                bad[["map", "network", "regime", "label", "error"]].to_string(),
            )
        df = df[df["error"].isna()]
    key = ["map", "network", "regime", "offset_h"]
    ref = df[df.label == "greedy0"].set_index(key)["p_union"].rename("p0")
    df = df.join(ref, on=key)
    df = df[df.p0 > 1e-3]  # skip cases where nothing is observable
    df["E"] = df.p_union / df.p0
    df["C"] = df.p_union / (df.p_union + df.hole_reach)
    df["S"] = df.E * df.C
    df["obs_frac"] = df.n_obs / df.n_cand
    pd.set_option("display.width", 200)
    for (net, reg), g in df.groupby(["network", "regime"]):
        print(f"\n== {net} / {reg} ({g.groupby(['map', 'offset_h']).ngroups} cases)")
        t = g.groupby("label").agg(
            E=("E", "mean"),
            C=("C", "mean"),
            S=("S", "mean"),
            P=("p_union", "mean"),
            obs=("obs_frac", "mean"),
        )
        print(t.sort_values("S", ascending=False).round(4).to_string())
        piv = g.pivot_table(index=["map", "offset_h"], columns="label", values="S")
        if {"default_w1", "current_w1"} <= set(piv):
            print(
                "win default vs current:",
                round((piv.default_w1 >= piv.current_w1 - 1e-12).mean(), 2),
            )


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("child")
    c.add_argument("variant")
    c.add_argument("argv", nargs=argparse.REMAINDER)
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--split", default="val")
    r.add_argument("--networks", nargs="+", default=list(NETWORKS))
    r.add_argument("--regimes", nargs="+", default=list(REGIMES))
    r.add_argument("--labels", nargs="+", default=list(CONFIGS))
    r.add_argument("--timelimit", default="60s")
    r.add_argument(
        "--offsets",
        type=float,
        nargs="+",
        default=[0.0, 12.0],
        help="event time offsets (h)",
    )
    r.add_argument("--parallel", type=int, default=2)
    s = sub.add_parser("summary")
    s.add_argument("path")
    a = p.parse_args()
    if a.cmd == "child":
        argv = a.argv[1:] if a.argv and a.argv[0] == "--" else a.argv
        child(a.variant, argv)
    elif a.cmd == "run":
        from multiprocessing.pool import ThreadPool

        import pandas as pd

        maps = [m for sp in a.split.split(",") for m in bench.SPLITS[sp]]
        todo = [
            (m, n, g, lab, a.timelimit, off)
            for m in maps
            for off in a.offsets
            for n in a.networks
            for g in a.regimes
            for lab in a.labels
        ]
        print(f"{len(todo)} runs", flush=True)
        rows = []
        with ThreadPool(a.parallel) as pool:
            for i, row in enumerate(pool.imap_unordered(run_one, todo)):
                rows.append(row)
                print(
                    f"  {i + 1}/{len(todo)} {row['map'][:12]} {row['network']} {row['regime']} "
                    f"{row['label']} {row.get('p_union', row.get('error'))}",
                    flush=True,
                )
                out = bench.RESULTS / f"{a.tag}.csv"
                pd.DataFrame(rows).to_csv(out, index=False)
        print(out)
        summary(out)
    else:
        summary(a.path)


if __name__ == "__main__":
    main()
