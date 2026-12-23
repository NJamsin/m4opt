import inspect
import shlex
import sys
import tomllib
import warnings
from itertools import pairwise  # noqa: F401
from pathlib import Path
from types import SimpleNamespace, UnionType
from typing import Annotated, Literal, Union, get_args, get_origin

import healpy as hp
import numpy as np
import synphot  # noqa: F401
import typer
from astropy import units as u
from astropy.coordinates import ICRS, Distance, SkyCoord  # noqa: F401
from astropy.table import QTable, vstack
from astropy.time import Time
from astropy_healpix import HEALPix
from click import UsageError
from docplex.mp.constants import EffortLevel, WriteLevel
from docplex.mp.progress import ProgressData, ProgressDataRecorder
from ligo.skymap import distance  # noqa: F401
from ligo.skymap.bayestar import rasterize
from ligo.skymap.io import read_sky_map
from pydantic import TypeAdapter
from scipy import stats  # noqa: F401

from m4opt import __version__
from m4opt import networks as net
from m4opt._cli.core import app
from m4opt.dynamics import nominal_roll
from m4opt.fov import footprint_healpix
from m4opt.milp import Model
from m4opt.observer import EarthFixedObserverLocation
from m4opt.synphot import TabularScaleFactor, observing  # noqa: F401
from m4opt.synphot.extinction import DustExtinction  # noqa: F401
from m4opt.utils.console import progress, status
from m4opt.utils.numpy import clump_nonzero_inclusive, full_indices

from ._adaptive import (
    QUANTILES,
    add_depth_constraints,
    add_exptime_vars,
    add_region_constraints,
    add_slew_constraints,
    check_adaptive,
    detected_pixels,
    exptime_map,
    exptime_quantiles,
    field_exptime_max,
    greedy_plan,
    plan_efficiency,
    preselect_depth,
    reachable_fields,
    region_start,
    useful_exptime_min,
)
from ._capacity import capacity_cuts as find_capacity_cuts
from ._capacity import energy_cuts, visits_fit
from ._preselection import coverage_diagnostics, hole_radius, preselect
from ._skymap_cut import region_mask
from ._types import PhysicalQuantity
from .schedule import (
    invert_footprints,
    invert_footprints_to_regions,  # noqa: F401
    prepare_piecewise_breakpoints,  # noqa: F401
)

"""
Implementation of a multiple missions scheduler using a network class.
Work in progress
"""


# Helper class/functions to have different configurations for each mission of the netwrok
class PerMission:
    """Helper class: can overwrite an option via a config file."""

    def __init__(self, parser=None):
        self.parser = parser  # None -> pydantic validation after annotation


def _per_mission_spec(func):
    """{param: (type, parser)} for the PerMission marked parameters."""
    spec = {}
    for name, p in inspect.signature(func).parameters.items():
        if get_origin(p.annotation) is Annotated:
            base, *meta = get_args(p.annotation)
            marker = next((m for m in meta if isinstance(m, PerMission)), None)
            if marker:
                spec[name] = (base, marker.parser)
    return spec


def _is_list_type(tp):
    if get_origin(tp) in (Union, UnionType):
        args = [a for a in get_args(tp) if a is not type(None)]
    else:
        args = [tp]
    return len(args) == 1 and get_origin(args[0]) is list


def _parse(name, tp, parser, value):
    try:
        if parser is None:
            if _is_list_type(tp) and not isinstance(value, list):
                value = [value]  # cheat for the bandpass list for a unique bandpass
            parser = TypeAdapter(tp).validate_python
        return parser(value)
    except Exception as e:
        raise UsageError(
            f"Invalid value for '{name}' in config: {value!r} ({e})"
        ) from None


def load_config(path, network, spec):
    """Return {section_lower: {param: parsed value}}."""
    if path is None:
        return {}
    path = Path(path)
    with open(path, "rb") as f:
        if path.suffix in (".yml", ".yaml"):
            import yaml

            raw = yaml.safe_load(f) or {}
        elif path.suffix == ".toml":
            raw = tomllib.load(f)
        else:
            raise UsageError("Config file must be .yml, .yaml or .toml")

    names = {m.name.lower() for m in network}
    if "default" in names:
        raise UsageError("'default' is reserved and can't be a mission name.")

    cfg = {}
    for section, values in raw.items():
        key = section.lower()
        if key != "default" and key not in names:
            raise UsageError(
                f"Section '{section}' is neither 'default' nor a mission of network "
                f"'{network.name}' ({', '.join(sorted(names))})."
            )
        unknown = set(values) - spec.keys()
        if unknown:
            raise UsageError(
                f"[{section}] unknown parameter(s): {sorted(unknown)}. "
                f"Choose from: {', '.join(spec)}."
            )
        cfg[key] = {n: _parse(n, *spec[n], v) for n, v in values.items()}
    return cfg


def resolve_params(network, cfg, spec, cli_values, visits):
    """Priority : mission specific in a section > section 'default' > CLI arg."""
    default_cfg = cfg.get("default", {})
    params = {}
    for m in network:
        mine = cfg.get(m.name.lower(), {})
        d = {n: mine.get(n, default_cfg.get(n, cli_values[n])) for n in spec}
        ns = SimpleNamespace(**d)
        ns.visit_bandpasses, ns.visit_exptime_min_s = prepare_visit_configuration(
            visits, d["bandpass"], d["exptime_min"]
        )
        params[m.name] = ns
    return params


LARGE_EXPTIME = 1e10


def remap_footprints(footprints, pixel_map):
    return [pixel_map[footprint] for footprint in footprints]


def prepare_visit_configuration(
    visits, bandpass, exptime_min
):  # need modification because for now filter change is not really supported but diff filter per mission should be ok
    if visits < 1:
        raise UsageError("The number of visits must be at least one.")
    if not exptime_min:
        raise UsageError("Specify at least one minimum exposure time.")

    visit_bandpasses = [
        bandpass[i % len(bandpass)] if bandpass else None for i in range(visits)
    ]
    visit_exptime_min_s = u.Quantity(
        [exptime_min[i % len(exptime_min)] for i in range(visits)]
    ).to_value(u.s)
    return visit_bandpasses, visit_exptime_min_s


def build_mission_table(
    mission_name,
    mission_obj,  # missions[mission_name]
    *,
    field_vars,  # dict
    time_field_visit_vars,  # dict
    n_fields,  # dict
    target_coords,
    rolls,
    field_ids,  # dicts
    visit_bandpasses,  # dict
    solution,
    visits,
    skygrid,
    max_fields,
    exptime_min,
    exptime_max,
    visit_exptime_min_s,
    obstimes,
    deadline,
    delay,
    meta_common,  # common val for all missions
    objective_value,
    model,
    has_model,
    exptime_field_vars=None,  # dict; None with a fixed exposure time
):
    nf = n_fields[mission_name]

    # per mission value extraction
    if solution is None:
        field_values = np.zeros(nf, dtype=bool)
        time_field_visit_values = np.empty((nf, visits))
        exptime_field_values = np.empty((nf, visits))
    else:
        field_values = solution.get_values(field_vars[mission_name]) >= 0.5
        time_field_visit_values = solution.get_values(
            time_field_visit_vars[mission_name]
        )
        if exptime_field_vars is None:
            exptime_field_values = np.tile(visit_exptime_min_s, (nf, 1))
        else:
            # The same exposure time for all of the visits of a field.
            exptime_field_values = np.tile(
                solution.get_values(exptime_field_vars[mission_name])[:, np.newaxis],
                visits,
            )

    # per mission table
    idx = np.flatnonzero(field_values)
    n_obs = idx.size * visits
    print(
        "visit_exptime_min_s:",
        type(visit_exptime_min_s),
        getattr(visit_exptime_min_s, "shape", None),
        visit_exptime_min_s,
    )
    table = QTable(
        {
            "action": np.full(n_obs, "observe"),
            "start_time": obstimes[0]
            + (
                time_field_visit_values[field_values]
                - 0.5 * exptime_field_values[field_values]
            ).ravel()
            * u.s,
            "duration": exptime_field_values[field_values].ravel() * u.s,
            "target_coord": target_coords[mission_name][
                np.tile(idx[:, np.newaxis], visits)
            ].ravel(),
            "roll": rolls[mission_name][np.tile(idx[:, np.newaxis], visits)].ravel(),
            "field_id": field_ids[mission_name][
                np.tile(idx[:, np.newaxis], visits)
            ].ravel(),
            "bandpass": np.tile(
                np.array([b or "" for b in visit_bandpasses], dtype=str),
                idx.size,
            ),
        },
        descriptions={
            "action": "Action for the spacecraft",
            "start_time": "Start time of segment",
            "duration": "Duration of segment",
            "target_coord": "Coordinates of the center of the FOV",
            "roll": "Position angle of the FOV",
            "field_id": "The mission's ID for the field observed",
            "bandpass": "Detector bandpass",
        },  # identiques
    )
    table.sort("start_time")

    # mission's intrinsic observer (not common)
    table.add_column(
        mission_obj.observer_location(table["start_time"]),
        index=3,
        name="observer_location",
    )
    table["observer_location"].info.description = "Position of the spacecraft"

    # slew
    if len(table) > 0:
        nrows = len(table) - 1
        slew_duration = mission_obj.slew.time(
            table["target_coord"][:-1],
            table["target_coord"][1:],
            table["roll"][:-1],
            table["roll"][1:],
        )
        changed = table["bandpass"][:-1] != table["bandpass"][1:]
        slew_duration[changed] = np.maximum(
            slew_duration[changed], mission_obj.filter_exchange_time
        )
        slew_table = QTable(
            {
                "action": np.full(nrows, "slew"),
                "start_time": (table["start_time"] + table["duration"])[:-1],
                "duration": slew_duration,
                "bandpass": np.full(nrows, ""),
            }
        )
        table = vstack((table, slew_table))
    table.sort("start_time")

    # mission's specific meta data
    if len(table) > 0:
        total_time_by_action = (
            table["action", "duration"].group_by("action").groups.aggregate(np.sum)
        )
        table.meta["total_time"] = {
            str(row["action"]): row["duration"].to(u.s) for row in total_time_by_action
        }
        table.meta["total_time"]["slack"] = (
            deadline - delay - total_time_by_action["duration"].sum()
        ).to(u.s)
    else:
        table.meta["total_time"] = {}

    table.meta.update(
        {
            "command": shlex.join(sys.argv),
            "version": __version__,
            "args": {
                **meta_common,
                "mission": mission_obj.name,
                "bandpass": visit_bandpasses,
                "deadline": deadline,
                "delay": delay,
                "skygrid": skygrid,
                "max_fields": max_fields,
                "exptime_min": exptime_min,
                "exptime_max": exptime_max,
            },
            "objective_value": objective_value,
            "best_bound": model.best_bound / model.objective_scale if has_model else 0,
            "solution_status": (
                model.solve_details.status
                if has_model
                else "infeasible, no observable fields or pixels"
            ),
            "solution_time": (model.solve_details.time if has_model else 0) * u.s,
        }
    )
    return table


@app.command()
@progress()
def schedule_network(
    skymap: Annotated[
        typer.FileBinaryRead,
        typer.Argument(help="Sky map filename", metavar="INPUT.multiorder.fits"),
    ],
    schedule: Annotated[
        str,
        typer.Argument(
            help="Output filename for generated schedule, attention, don't provide the extension, the scheduler will produce several out files (1 per mission)",
            metavar="SCHEDULE.ecsv",
        ),
    ],
    config: Annotated[
        Path | None,
        typer.Option(
            "--config",
            exists=True,
            dir_okay=False,
            help="YAML/TOML file with per-mission parameters (max_fields, bandpass, exptime_min). "
            "Takes precedence over the CLI options",
        ),
    ] = None,
    exptime_min: Annotated[
        list[PhysicalQuantity[u.physical.time]],
        PerMission(),
        typer.Option(
            help="Minimum exposure time for each observation. Repeat the "
            "option to give each bandpass its own exposure time, in the same "
            "order as --bandpass; a single value applies to every bandpass",
        ),
    ] = (30 * u.s,),
    skygrid: Annotated[
        str | None,
        PerMission(),
        typer.Option(
            help="Name of sky grid to use, if the mission supports multiple sky grids.",
        ),
    ] = None,
    event_time: Annotated[
        Time | None,
        typer.Option(
            help="Time of the event, which --delay and --deadline are measured "
            "from. Defaults to the DATE-OBS field in the sky map header.",
        ),
    ] = None,
    delay: Annotated[
        PhysicalQuantity[u.physical.time],
        PerMission(),
        typer.Option(
            help="Delay from time of event until the start of observations",
        ),
    ] = 0 * u.day,
    deadline: Annotated[
        PhysicalQuantity[u.physical.time],
        PerMission(),
        typer.Option(
            help="Maximum time from event until the end of observations",
        ),
    ] = 1 * u.day,
    time_step: Annotated[
        PhysicalQuantity[u.physical.time],
        typer.Option(
            help="Time step for evaluating field of regard",
        ),
    ] = 1 * u.min,
    exptime_max: Annotated[
        PhysicalQuantity[u.physical.time],
        PerMission(),
        typer.Option(
            help="Maximum exposure time for each observation",
        ),
    ] = np.inf * u.s,
    absmag_mean: Annotated[
        float | None,
        typer.Option(
            help="Mean AB absolute magnitude of source",
            show_default="disable adaptive exposure time",
        ),
    ] = None,
    absmag_stdev: Annotated[
        float,
        typer.Option(
            help="Standard deviation of AB absolute magnitude of source",
            show_default="AB absolute magnitude is fixed at the value provided by --absmag-mean",
        ),
    ] = 0.0,
    appmag_dist: Annotated[
        bool, typer.Option(help="Enable point-wise distribution of apparent magnitude")
    ] = True,
    snr: Annotated[float, typer.Option(help="Signal to noise ratio for detection")] = 5,
    bandpass: Annotated[
        list[str] | None,
        PerMission(),
        typer.Option(
            help="Name of detector bandpass. Repeat the option to cycle through "
            "several bandpasses on successive visits; for example, "
            "--bandpass g --bandpass r observes each field in g and then in r. "
            "Visits are grouped into contiguous blocks of a single bandpass so "
            "that the filter is exchanged only between blocks."
        ),
    ] = None,  # must be changed to have per facility filter !
    visits: Annotated[int, typer.Option(min=1, help="Number of visits")] = 1,
    cadence: Annotated[
        PhysicalQuantity[u.physical.time],
        typer.Option(
            help="Minimum time between the end of a visit of a field and the "
            "start of its next visit"
        ),
    ] = 30 * u.min,
    nside: Annotated[int, typer.Option(help="HEALPix resolution")] = 512,
    max_fields: Annotated[
        int,
        PerMission(),
        typer.Option(
            min=0,
            help="Consider only this many of the most probable fields. Raising "
            "it grows the problem roughly quadratically",
        ),
    ] = 50,
    preselection_method: Annotated[
        Literal["auto", "pixel", "tile", "depth"],
        typer.Option(
            help="Method to use for the preselection of the fields to schedule. "
            "`pixel`: joint selection that avoids counting the probability of a pixel "
            "more than once; for a fixed exposure time (can lead to small gaps in "
            "the coverage). "
            "`tile`: the most probable fields of each telescope, independently. "
            "`depth`: the fields of a quick plan of the whole network that accounts "
            "for the exposure times, then those with the most detectable "
            "probability; for an adaptive exposure time only. "
            "`auto`: `depth` with --absmag-mean, `pixel` otherwise"
        ),
    ] = "auto",
    overlap_weight: Annotated[
        float,
        typer.Option(
            min=0,
            max=1,
            help="Weight of the hole term of the joint preselection (`--preselection-method pixel`). "
            "0 = plain greedy on new probability; larger values favour fields that fill holes "
            "between already selected fields and penalise fields that would create holes "
            "(gain = new + 0.375 w (new probability in holes - probability of created holes)). "
            "The default 1 is the tuned value",
        ),
    ] = 1,
    max_prob: Annotated[
        float,
        typer.Option(
            min=0,
            help="Only consider fields that overlap the credible region of this "
            "level (e.g. 0.9); the plan still maximizes the probability of the "
            "whole sky map",
        ),
    ] = np.inf,
    max_area: Annotated[
        PhysicalQuantity[u.physical.solid_angle] | None,
        typer.Option(
            help="Only consider fields that overlap the most probable region of "
            "this solid angle (e.g. '100 deg2'); the plan still maximizes the "
            "probability of the whole sky map",
        ),
    ] = np.inf * u.sr,
    timelimit: Annotated[
        PhysicalQuantity[u.physical.time],
        typer.Option(
            help="Time limit for MILP solver",
            rich_help_panel="Solver Options",
        ),
    ] = 1 * u.h,
    memory: Annotated[
        PhysicalQuantity[u.physical.data_quantity],
        typer.Option(
            help="Maximum solver memory usage before terminating",
            rich_help_panel="Solver Options",
        ),
    ] = np.inf * u.GiB,
    jobs: Annotated[
        int,
        typer.Option(
            "--jobs",
            "-j",
            min=0,
            help="Number of threads for parallel processing, or 0 for all cores",
            rich_help_panel="Solver Options",
        ),
    ] = 0,
    cutoff: Annotated[
        float | None,
        typer.Option(
            min=0,
            max=1,
            help="Objective cutoff. Give up if there are no feasible solutions with objective value greater than or equal to this value",
            rich_help_panel="Solver Options",
        ),
    ] = None,
    mip_emphasis: Annotated[
        Literal[
            "balanced",
            "feasibility",
            "optimality",
            "bestbound",
            "hiddenfeas",
            "heuristic",
        ],
        typer.Option(
            help="CPLEX MIP emphasis (parameter emphasis.mip). The default `balanced` "
            "is CPLEX's own default. `feasibility` is what `m4opt schedule` uses "
            "whenever a time limit is set; on network models it can fail to find any "
            "solution within the time limit",
            rich_help_panel="Solver Options",
        ),
    ] = "balanced",
    write_progress: Annotated[
        typer.FileTextWrite | None,
        typer.Option(
            help="Save a time series of the CPLEX objective value and best bound to this file",
            metavar="PROGRESS.ecsv",
            rich_help_panel="Solver Options",
        ),
    ] = None,
    write_model: Annotated[
        typer.FileBinaryWrite | None,
        typer.Option(
            help="Export the MILP model in LP, SAV, or MPS format. Mainly useful for troubleshooting purposes",
            metavar="MODEL.{lp,mps,sav}[.gz]",
            rich_help_panel="Solver Options",
        ),
    ] = None,
    capacity_cuts: Annotated[
        bool,
        typer.Option(
            help="Bound the number of fields of each telescope in every stretch of "
            "time between the start and the end of observability windows, counting "
            "the slews and, with several visits, the cadence (see "
            "`m4opt._cli._capacity`). Without it, the only bound is "
            "(deadline - delay) / exposure time, which ignores the slews and the "
            "windows of the fields: the solver then often cannot prove a plan "
            "optimal when the windows are tight",
            rich_help_panel="Solver Options",
        ),
    ] = True,
    network: Annotated[
        net.Network,
        typer.Option(
            "--network",
            help="Network of telescopes to use for the scheduler.",
            show_default="ground",
        ),
    ] = net.ground,
    write_candidates: Annotated[
        str | None,
        typer.Option(
            help="Save observable candidate fields and their HEALPix footprints for each mission to an NPZ file. The input is a suffix, the saved files will be named as <suffix>_<mission>.npz",
            metavar="<suffix>_<mission>.npz",
        ),
    ] = None,
):
    r"""
    Generate an observing plan for a (GW) skymap.

    This is a work in progress, major changes are expected.
    Supports a fixed exposure time and, with `--absmag-mean`, an adaptive one.

    # m4opt schedule-network

    ### Current state: only a mono-filter version, adaptation of the [problem 1](https://m4opt.readthedocs.io/en/latest/design/milp.html#problem-1-fixed-exposure-time) (fixed exposure time), [problem 3](https://m4opt.readthedocs.io/en/latest/design/milp.html#problem-3-variable-exposure-time) (variable exposure time) and problem 4 (the same with a distribution of absolute magnitudes) from the documentation

    ### Adaptive exposure time:
    With `--absmag-mean`, each field has its own exposure time, between `--exptime-min` and the longest one that its windows and `--exptime-max` allow. The exposure time that detects the source depends on the telescope (detector, bandpass), so it is computed for each of them. Exposures of several telescopes, or several visits, are not added up. The fields that cannot detect the source in any pixel are discarded before the preselection.

    By default, the apparent magnitude of the source has a distribution in each pixel, as in `m4opt schedule`: it combines the distance of the sky map with `--absmag-mean` and `--absmag-stdev`, and the schedule maximizes the probability of detection. If several telescopes observe a pixel, the most sensitive exposure counts. The solver groups the pixels that lie in the same fields, with a piecewise linear detection curve for each group (error of at most 0.5%), so `best_bound` is approximate; `objective_value` is computed from the pixels. With `--no-appmag-dist`, the source has the magnitude `--absmag-mean` at the mean distance of the sky map, and a pixel is either detected or not.

    ### Different preselection:
    The network scheduler can be used with three different preselection methods. The default, `auto`, is `depth` with an adaptive exposure time and `pixel` with a fixed one:
    - `pixel`: the preselection of fields is made jointly by a greedy selection on the marginal probability gain of a tile, plus a hole term: probability of the new pixels that fall in a hole of the current coverage (closure of the covered area, radius half the smallest field width) minus the probability of the holes the tile would create. `--overlap-weight` (0 to 1) scales this term; 0 is the plain greedy on new probability. Hole diagnostics are written to `meta["preselection"]` of each schedule.
    - `tile`: the preselection of fields is the same as in `m4opt schedule` with fields being preselected independantly for each telescope of the network (will lead to superposition of preselected tiles). For a given number of tiles, will cover a smaller surface than the pixel method.
    - `depth`: only with an adaptive exposure time. The other methods ignore the time that a field takes: `pixel` gives a region to the telescope with the largest field of view, even if it would need hours to detect the source there. This method first makes a quick greedy plan of the whole network, with the exposure times, the windows and the slews, and selects its fields. The remaining places go to the fields of each telescope with the most detectable probability; fields of different telescopes can overlap.

    ### Constraints:
    - FoV, slew, cuts exactly the same → **mission specific constraints grows linearly with the number of facilities**
    - Joint coverage constraints: `pixel_vars` is now shared across all facilities, concatenate all individual missions' `good pixels`.
    - Cadence: with `--visits` > 1, visit k + 1 of a field starts at least `--cadence` after the end of visit k, as in `m4opt schedule`. Fields whose windows cannot hold all of their visits at this cadence are discarded before the preselection.
    - Capacity cuts (`--capacity-cuts`, on by default): for each facility, the fields whose whole observability window lies in $[a, b]$ are at most $\lfloor (b - a + s) / (E + s) \rfloor$, with $E$ the exposure time of all the visits of a field and $s$ the shortest slew. With several visits, visit $k$ is also confined by the cadence to a shorter stretch, $b - a$ minus the exposures and cadences of the other visits, which gives a tighter bound when the cadence is long compared to the windows. The relaxation of the slew constraints is too weak to see this, so without them the solver often cannot prove a plan optimal when the windows are tight. With an adaptive exposure time, similar cuts bound the time itself: the exposure times and the slews of the fields whose windows lie in $[a, b]$ add up to at most $b - a + s$. Each observed field also gets at least the exposure time that detects the source in one of its pixels.

    ### Configuration:
    A `.yaml/yml/toml`configuration file can be passed as an option to the CLI to specify per missions parameters. The parameters declared in the configuration file will override the CLI options.
    Supported parameters are:
    - `exptime_min`
    - `skygrid`
    - `delay`
    - `deadline`
    - `exptime_max`
    - `bandpass`
    - `max_fields`

    ### Objective
    Same implementation (so $\max \sum_i \rho_i \, p_i$) but with

    $$p_i \le \sum_f \sum_{j \in J_i^{(f)}} m_{f,j} \quad \forall i$$

    With:
    - $\sum_f$ a sum over the different facilities (missions) considered
    - $m_{f,j}$ is the $j$-th field of facility $f$
    - $J_i^{(f)}$ is the set of indices of fields that contain the pixel $i$ for facility $f$

    **Note:** The only shared var important to the MILP problem is the pixels covered. Hence, pixel probability is only counted once even if multiple telescopes observe it.
    """
    # parse config
    spec = _per_mission_spec(schedule_network)
    cfg = load_config(config, network, spec)
    loc = locals()
    cli_values = {n: loc[n] for n in spec}
    params = resolve_params(network, cfg, spec, cli_values, visits)
    if all(p.max_fields <= 0 for p in params.values()):
        warnings.warn(
            "max_fields = 0 for every mission of the network: the schedules will be empty."
        )

    with status(f"Using network: {network.name}"):
        adaptive_exptime = absmag_mean is not None

    if preselection_method == "depth" and not adaptive_exptime:
        raise UsageError("--preselection-method=depth requires --absmag-mean.")

    adaptive_bandpass = {}
    if adaptive_exptime:
        for mission in network:
            p = params[mission.name]
            if p.max_fields > 0:
                adaptive_bandpass[mission.name] = check_adaptive(
                    mission,
                    p.visit_bandpasses,
                    p.visit_exptime_min_s,
                    p.exptime_max.to_value(u.s),
                )
    # filter_changes = [lhs != rhs for lhs, rhs in pairwise(visit_bandpasses)] # not usable for now

    with status("loading sky map"):
        hpx = HEALPix(nside, frame=ICRS(), order="nested")
        skymap_moc = read_sky_map(skymap, moc=True)
        skymap_flat = rasterize(skymap_moc, hpx.level)
        if event_time is None:
            # The sky map carries the trigger time unless one was given.
            try:
                gps_time = skymap_moc.meta["gps_time"]
            except KeyError:
                raise UsageError(
                    f'The sky map "{skymap.name}" has no DATE-OBS in its header, '
                    "which is where the time of the event is read from. "
                    "Pass --event-time instead."
                ) from None
            event_time = Time(Time(gps_time, format="gps").utc, format="iso")
        else:
            # Convert the user-supplied time to ISO/UTC so that it is consistent with the rest of the code
            event_time = Time(event_time, format="iso", scale="utc")
        if (
            adaptive_exptime
            and appmag_dist
            and not {"DISTMU", "DISTSIGMA"} <= set(skymap_flat.colnames)
        ):
            raise UsageError(
                "The sky map has no distance in each pixel, so the distribution of "
                "the apparent magnitude is unknown: --absmag-mean cannot be used."
            )
        # The region given by --max-prob/--max-area (the whole sky by default).
        in_region = region_mask(np.asarray(skymap_flat["PROB"]), max_prob, max_area)

    # The same cadence for every mission.
    cadence_s = cadence.to_value(u.s)

    with status("propagating orbit"):
        observer_locations = {}
        obstimes = {}
        for mission in network:
            obstimes[mission.name] = event_time + np.arange(
                params[mission.name].delay,
                params[mission.name].deadline + time_step,
                time_step,
                like=time_step,
            )
            observer_locations[mission.name] = mission.observer_location(
                obstimes[mission.name]
            )

    with status("evaluating field of regard"):
        target_coords = {}
        field_ids = {}
        observable_intervals = {}
        for mission in network:
            if not isinstance(mission.skygrid, dict):
                target_coords[mission.name] = mission.skygrid
            elif params[mission.name].skygrid in mission.skygrid:
                target_coords[mission.name] = mission.skygrid[
                    params[mission.name].skygrid
                ]
            else:
                raise UsageError(
                    f"skygrid '{params[mission.name].skygrid}' not found. Options: {', '.join(map(str, mission.skygrid))}"
                )

            # The row of the grid is the mission's own name for the field. A
            # mission that numbers its fields leaves gaps, masked out of the grid
            # and dropped here so that everything below is dense.
            keep = ~target_coords[mission.name].mask
            field_ids[mission.name] = np.arange(len(target_coords[mission.name]))[keep]
            target_coords[mission.name] = target_coords[mission.name].unmasked[keep]
            # FIXME: https://github.com/astropy/astropy/issues/17030
            target_coords[mission.name] = SkyCoord(
                target_coords[mission.name].ra, target_coords[mission.name].dec
            )
            obs = obstimes[mission.name]
            obstimes_s = (obs - obs[0]).to_value(u.s)
            observable_intervals[mission.name] = np.asarray(
                [
                    obstimes_s[intervals]
                    for intervals in clump_nonzero_inclusive(
                        mission.constraints(
                            observer_locations[mission.name],
                            target_coords[mission.name][:, np.newaxis],
                            obs,
                        )
                    )
                ],
                dtype=object,
            )

            # Keep only intervals that are at least as long as the exposure time.
            exptime_min_s = params[mission.name].visit_exptime_min_s.min()
            observable_intervals[mission.name] = np.asarray(
                [
                    intervals[intervals[:, 1] - intervals[:, 0] >= exptime_min_s]
                    for intervals in observable_intervals[mission.name]
                ],
                dtype=object,
            )

            # Discard fields that are not observable, those whose windows cannot
            # hold all the visits at the cadence, and all the fields of a
            # mission disabled with max_fields = 0.
            good = np.asarray(
                [
                    len(intervals) > 0
                    and visits_fit(
                        intervals, params[mission.name].visit_exptime_min_s, cadence_s
                    )
                    for intervals in observable_intervals[mission.name]
                ],
                dtype=bool,
            ) & (params[mission.name].max_fields > 0)
            observable_intervals[mission.name] = observable_intervals[mission.name][
                good
            ]
            target_coords[mission.name] = target_coords[mission.name][good]
            field_ids[mission.name] = field_ids[mission.name][good]

    with status("calculating footprints"):
        rolls = {}
        global_good_pixels = {}  # try to have a unique pixel var for multiple mission
        footprints = {}
        n_fields = {}
        n_pixels = {}
        skymap_flat_full = skymap_flat
        all_footprints = {}
        for mission in network:
            if isinstance(mission.observer_location, EarthFixedObserverLocation):
                rolls[mission.name] = np.zeros(len(target_coords[mission.name])) * u.deg
            else:
                # Compute nominal roll angles for optimal solar power.
                # The nominal roll angle varies as a function of sky position and time.
                # We compute it for the start of the schedule because we assume that it
                # does not change much over the duration.
                rolls[mission.name] = nominal_roll(
                    observer_locations[mission.name][0],
                    target_coords[mission.name],
                    event_time,
                )
            footprints[mission.name] = footprint_healpix(
                hpx, mission.fov, target_coords[mission.name], rolls[mission.name]
            )
            all_footprints[mission.name] = footprints[mission.name]

            # Consider only the fields that overlap the region given by
            # --max-prob/--max-area, whichever the preselection method.
            good = np.flatnonzero(
                [in_region[footprint].any() for footprint in footprints[mission.name]]
            )
            target_coords[mission.name] = target_coords[mission.name][good]
            rolls[mission.name] = rolls[mission.name][good]
            footprints[mission.name] = footprints[mission.name][good]
            observable_intervals[mission.name] = observable_intervals[mission.name][
                good
            ]
            field_ids[mission.name] = field_ids[mission.name][good]

        if adaptive_exptime:
            # Before the preselection, so that it does not spend its fields on
            # those where this telescope cannot detect the source.
            pix_prob = np.asarray(skymap_flat_full["PROB"])
            exptime_pixel_s = {}  # all-sky; infinite outside of the footprints
            exptime_field_max_s = {}
            for mission in network:
                name = mission.name
                exptime_pixel_s[name] = np.full(
                    (len(pix_prob), len(QUANTILES)) if appmag_dist else len(pix_prob),
                    np.inf,
                    dtype=np.float32 if appmag_dist else float,
                )
                exptime_field_max_s[name] = np.asarray(
                    [
                        field_exptime_max(
                            intervals,
                            visits,
                            cadence_s,
                            params[name].exptime_max.to_value(u.s),
                        )
                        for intervals in observable_intervals[name]
                    ]
                )
                if len(footprints[name]) == 0:
                    continue
                pixels = np.unique(np.concatenate(footprints[name]))
                sight = (
                    mission.detector,
                    adaptive_bandpass[name],
                    observer_locations[name][0],
                    obstimes[name][0],
                    hpx.healpix_to_skycoord(pixels),
                    snr,
                    absmag_mean,
                )
                exptime_pixel_s[name][pixels] = (
                    exptime_quantiles(
                        *sight,
                        absmag_stdev,
                        skymap_flat_full["DISTMU"][pixels],
                        skymap_flat_full["DISTSIGMA"][pixels],
                    )
                    if appmag_dist
                    else exptime_map(*sight, skymap_moc.meta.get("distmean"))
                )
                good = np.flatnonzero(
                    reachable_fields(
                        footprints[name],
                        exptime_field_max_s[name],
                        exptime_pixel_s[name],
                        pix_prob,
                    )
                )
                print(
                    f"{name}: {len(good)} of {len(footprints[name])} observable "
                    "fields can detect the source"
                )
                target_coords[name] = target_coords[name][good]
                rolls[name] = rolls[name][good]
                footprints[name] = footprints[name][good]
                observable_intervals[name] = observable_intervals[name][good]
                field_ids[name] = field_ids[name][good]
                exptime_field_max_s[name] = exptime_field_max_s[name][good]

        preselection_diag = None
        if preselection_method == "auto":
            preselection_method = "depth" if adaptive_exptime else "pixel"
        if preselection_method == "depth":

            def slew_matrix(name, idx):
                i, j = np.triu_indices(len(idx), 1)
                matrix = np.zeros((len(idx), len(idx)))
                matrix[i, j] = (
                    missions_by_name[name]
                    .slew.time(
                        target_coords[name][idx[i]],
                        target_coords[name][idx[j]],
                        rolls[name][idx[i]],
                        rolls[name][idx[j]],
                    )
                    .to_value(u.s)
                )
                return matrix + matrix.T

            missions_by_name = {mission.name: mission for mission in network}
            selected, preselection_diag = preselect_depth(
                footprints,
                observable_intervals,
                slew_matrix,
                exptime_pixel_s,
                exptime_field_max_s,
                {name: p.visit_exptime_min_s[0] for name, p in params.items()},
                np.asarray(skymap_flat_full["PROB"], dtype=float),
                {name: p.max_fields for name, p in params.items()},
                visits,
                cadence_s,
            )
            print(
                f"Preselected {sum(map(len, selected.values()))} fields, "
                f"{sum(preselection_diag['plan_fields'].values())} of them in a "
                "greedy plan that detects a probability of "
                f"{preselection_diag['plan_probability']:.4f}"
            )
            for name, good in selected.items():
                n_fields[name] = len(good)
                target_coords[name] = target_coords[name][good]
                rolls[name] = rolls[name][good]
                footprints[name] = footprints[name][good]
                observable_intervals[name] = observable_intervals[name][good]
                field_ids[name] = field_ids[name][good]
                exptime_field_max_s[name] = exptime_field_max_s[name][good]
        elif preselection_method == "tile":
            # use the same "tile" approach as the default `schedule`
            for mission in network:
                # Never select a field with zero probability.
                n_max = params[mission.name].max_fields
                field_probs = np.asarray(
                    [
                        skymap_flat_full[footprint]["PROB"].sum()
                        for footprint in footprints[mission.name]
                    ]
                )
                good = np.flatnonzero(field_probs > 0)
                if len(good) > n_max:
                    good = good[np.argpartition(-field_probs[good], n_max)[:n_max]]
                n_fields[mission.name] = len(good)
                target_coords[mission.name] = target_coords[mission.name][good]
                rolls[mission.name] = rolls[mission.name][good]
                footprints[mission.name] = footprints[mission.name][good]
                observable_intervals[mission.name] = observable_intervals[mission.name][
                    good
                ]
                field_ids[mission.name] = field_ids[mission.name][good]
                if adaptive_exptime:
                    exptime_field_max_s[mission.name] = exptime_field_max_s[
                        mission.name
                    ][good]
        else:
            pix_prob = np.asarray(skymap_flat_full["PROB"])
            fps = {
                m.name: [np.asarray(fp) for fp in footprints[m.name]] for m in network
            }
            selected, presel_info = preselect(
                pix_prob,
                fps,
                {m.name: params[m.name].max_fields for m in network},
                nside,
                overlap_weight,
            )
            radius_px = hole_radius(fps)
            preselection_diag = coverage_diagnostics(
                pix_prob, fps, selected, nside, radius_px, presel_info["new_mass"]
            )
            preselection_diag["hole_radius_px"] = radius_px
            preselection_diag["runtime_s"] = presel_info["runtime_s"]
            print(
                f"Preselected {sum(map(len, selected.values()))} fields "
                f"in {presel_info['runtime_s']:.2f} s, "
                f"covering probability {preselection_diag['p_union']:.4f}; "
                f"holes: reachable {preselection_diag['hole_mass_reachable']:.4f}, "
                f"structural {preselection_diag['hole_mass_structural']:.4f}"
            )
            for mission in network:
                good = np.array(sorted(selected[mission.name]), dtype=int)
                n_fields[mission.name] = len(good)
                target_coords[mission.name] = target_coords[mission.name][good]
                rolls[mission.name] = rolls[mission.name][good]
                footprints[mission.name] = footprints[mission.name][good]
                observable_intervals[mission.name] = observable_intervals[mission.name][
                    good
                ]
                field_ids[mission.name] = field_ids[mission.name][good]
                if adaptive_exptime:
                    exptime_field_max_s[mission.name] = exptime_field_max_s[
                        mission.name
                    ][good]
        for mission in network:
            # save the candidates footprint for a later use
            if write_candidates is not None:
                write_candidates_mission = f"{write_candidates}_{mission.name}.npz"
                candidate_footprints = [
                    np.asarray(footprint, dtype=np.intp)
                    for footprint in footprints[mission.name]
                ]
                footprint_lengths = np.fromiter(
                    (len(footprint) for footprint in candidate_footprints),
                    dtype=np.intp,
                    count=len(candidate_footprints),
                )
                footprint_offsets = np.concatenate(
                    (np.zeros(1, dtype=np.intp), np.cumsum(footprint_lengths))
                )
                candidate_pixels = (
                    np.concatenate(candidate_footprints)
                    if candidate_footprints
                    else np.asarray([], dtype=np.intp)
                )
                candidate_probability = np.asarray(
                    [
                        skymap_flat[footprint]["PROB"].sum()
                        for footprint in candidate_footprints
                    ]
                )
                np.savez(
                    write_candidates_mission,
                    field_id=field_ids[mission.name],
                    ra_deg=target_coords[mission.name].ra.to_value(u.deg),
                    dec_deg=target_coords[mission.name].dec.to_value(u.deg),
                    roll_deg=rolls[mission.name].to_value(u.deg),
                    probability=candidate_probability,
                    footprint_pixels=candidate_pixels,
                    footprint_offsets=footprint_offsets,
                    nside=nside,
                    order="nested",
                )

            # Throw away pixels that are not contained in any fields.
            good_pixels = (
                np.unique(np.concatenate(footprints[mission.name]))
                if len(footprints[mission.name]) > 0
                else np.asarray([], dtype=np.intp)
            )
            global_good_pixels[mission.name] = good_pixels
            imap = np.empty(len(skymap_flat_full), dtype=np.intp)
            imap[good_pixels] = np.arange(len(good_pixels))
            footprints[mission.name] = remap_footprints(footprints[mission.name], imap)
            n_pixels[mission.name] = len(good_pixels)

            # pixels_to_fields_map[mission.name] = invert_footprints(footprints[mission.name], n_pixels[mission.name]) -> useless ?

    with status("calculating slew times"):
        slew_time_s = {}
        slew_indices = {}
        for mission in network:
            slew_i, slew_j = np.triu_indices(n_fields[mission.name], 1)
            slew_indices[mission.name] = (slew_i, slew_j)
            slew_time_s[mission.name] = mission.slew.time(
                target_coords[mission.name][slew_i],
                target_coords[mission.name][slew_j],
                rolls[mission.name][slew_i],
                rolls[mission.name][slew_j],
            ).to_value(u.s)

    # construct global pixel var
    all_pixels_global = np.unique(
        np.concatenate([global_good_pixels[m.name] for m in network])
    )
    # No observable pixel (e.g. no preselected field because the sky map, cut by
    # --max-prob, does not overlap where the telescopes can point): go
    # on with an empty model, which writes empty schedules with the status
    # "infeasible, no observable fields or pixels", like `m4opt schedule`.
    n_pixels_global = len(all_pixels_global)
    assert n_pixels_global >= max(n_pixels[m.name] for m in network), (
        "n_pixels_global < max local : bug dans l'union"
    )  # AI assert as a failsafe but should never appear

    # remap HEALPIX index to the all pixel var
    global_map = np.full(len(skymap_flat_full), -1, dtype=np.intp)
    global_map[all_pixels_global] = np.arange(n_pixels_global)

    skymap_flat_global = skymap_flat_full[all_pixels_global]

    # Remap each mission's footprint to the global footprint space
    footprints_global = {}
    pixels_to_fields_map_global = {}
    for mission in network:
        local_to_global = global_map[global_good_pixels[mission.name]]
        footprints_global[mission.name] = remap_footprints(
            footprints[mission.name], local_to_global
        )
        assert all((f >= 0).all() for f in footprints_global[mission.name]), (
            f"missing pixel for the union of mission {mission}"
        )
        pixels_to_fields_map_global[mission.name] = invert_footprints(
            footprints_global[mission.name], n_pixels_global
        )

    print(
        "skymap_full PROB:",
        float(skymap_flat_full["PROB"].min()),
        float(skymap_flat_full["PROB"].max()),
        float(skymap_flat_full["PROB"].mean()),
        float(skymap_flat_full["PROB"].sum()),
    )  # ← sum ≈ 1 ?
    print("skymap_full n_pixels:", len(skymap_flat_full))
    if n_pixels_global > 0:
        print(
            "all_pixels_global min/max:",
            all_pixels_global.min(),
            all_pixels_global.max(),
        )
    print(
        "frac PROB covered:",
        float(
            skymap_flat_full["PROB"][all_pixels_global].sum()
            / skymap_flat_full["PROB"].sum()
        ),
    )

    nside_skymap = hp.npix2nside(len(skymap_flat_full))
    ipix_peak = int(np.argmax(skymap_flat_full["PROB"]))
    # The flattened sky map is in NESTED ordering (see HEALPix(..., order="nested")).
    ra_peak, dec_peak = hp.pix2ang(nside_skymap, ipix_peak, nest=True, lonlat=True)
    print(
        f"skymap peak: RA={ra_peak:.2f} Dec={dec_peak:.2f} PROB={skymap_flat_full['PROB'][ipix_peak]:.3e}"
    )

    for m in network:
        tc = target_coords[m.name]
        if len(tc) == 0:
            print(
                f"{m.name}: n_obs=0, no field observable in the scheduling window or preselected"
            )
            continue
        sep = tc.separation(SkyCoord(ra_peak * u.deg, dec_peak * u.deg)).deg
        i_best = int(np.argmin(sep))
        print(
            f"{m.name}: n_obs={len(tc)}, best field to peak = {sep[i_best]:.2f} deg, "
            f"field RA/Dec = ({tc[i_best].ra.deg:.2f}, {tc[i_best].dec.deg:.2f})"
        )

    # do the MILP model
    with Model(
        timelimit=timelimit, jobs=jobs, memory=memory, lowercutoff=cutoff
    ) as model:
        # Model() sets the feasibility emphasis whenever there is a time limit:
        # override it with the requested one.
        model.context.cplex_parameters.emphasis.mip = getattr(
            model.cplex.parameters.emphasis.mip.values, mip_emphasis
        )
        # Scale of the objective given to the solver (see "adding objective").
        objective_scale = model.objective_scale = 1.0
        with status("assembling MILP model"):
            if not adaptive_exptime:
                pixel_vars = model.binary_vars(n_pixels_global)

            field_vars = {}
            time_field_visit_vars = {}
            exptime_field_vars = {}  # adaptive exposure time only
            exptime_field_min_s = {}
            for mission in network:
                field_vars[mission.name] = model.binary_vars(n_fields[mission.name])
                time_field_visit_vars[mission.name] = model.continuous_vars(
                    (n_fields[mission.name], visits),
                )
                if adaptive_exptime:
                    exptime_field_min_s[mission.name] = useful_exptime_min(
                        footprints_global[mission.name],
                        exptime_pixel_s[mission.name][all_pixels_global],
                        exptime_field_max_s[mission.name],
                        params[mission.name].visit_exptime_min_s[0],
                        np.asarray(skymap_flat_global["PROB"]),
                    )
                    exptime_field_vars[mission.name] = add_exptime_vars(
                        model,
                        field_vars[mission.name],
                        exptime_field_min_s[mission.name],
                        exptime_field_max_s[mission.name],
                    )

            # Add constraints on observability windows for each field
            with status("adding field of regard constraints"):
                for mission in network:
                    for time_visit_vars, exptime, intervals in zip(
                        time_field_visit_vars[mission.name],
                        np.tile(exptime_field_vars[mission.name][:, np.newaxis], visits)
                        if adaptive_exptime
                        else np.tile(
                            params[mission.name].visit_exptime_min_s,
                            (n_fields[mission.name], 1),
                        ),
                        observable_intervals[mission.name],
                    ):
                        assert len(intervals) > 0
                        begin, end = intervals.T
                        if len(intervals) == 1:
                            model.add_constraints_(
                                time_visit_vars - begin - 0.5 * exptime >= 0
                            )
                            model.add_constraints_(
                                time_visit_vars - end + 0.5 * exptime <= 0
                            )
                        else:
                            visit_interval_vars = model.binary_vars(
                                (visits, len(intervals))
                            )
                            for interval_vars in visit_interval_vars:
                                model.add_constraint_(
                                    model.sum_vars_all_different(interval_vars) >= 1
                                )
                            exptime_per_visit = exptime[..., np.newaxis]
                            model.add_indicators(
                                visit_interval_vars,
                                time_visit_vars[:, np.newaxis]
                                - begin
                                - 0.5 * exptime_per_visit
                                >= 0,
                            )
                            model.add_indicators(
                                visit_interval_vars,
                                time_visit_vars[:, np.newaxis]
                                - end
                                + 0.5 * exptime_per_visit
                                <= 0,
                            )

                    # Two observations are separated by half of each of their exposure
                    # times, so a pair drawn from consecutive visits is separated by the
                    # mean of theirs. Both the cadence and the slew constraints below
                    # measure that separation.
                    params[mission.name].mean_consecutive_exptime_s = 0.5 * (
                        params[mission.name].visit_exptime_min_s[:-1]
                        + params[mission.name].visit_exptime_min_s[1:]
                    )

            if visits > 1:
                with status("adding cadence constraints"):
                    # Visit k + 1 of an observed field comes at least the cadence
                    # after the end of visit k (as in `m4opt schedule`). For a field
                    # that is not observed, the visits are only kept in order.
                    for mission in network:
                        model.add_constraints_(
                            (
                                time_field_visit_vars[mission.name][:, 1:]
                                - time_field_visit_vars[mission.name][:, :-1]
                            )
                            >= (
                                (
                                    cadence_s * field_vars[mission.name]
                                    + exptime_field_vars[mission.name]
                                )[:, np.newaxis]
                                if adaptive_exptime
                                else np.multiply.outer(
                                    field_vars[mission.name],
                                    cadence_s
                                    + params[mission.name].mean_consecutive_exptime_s,
                                )
                            )
                        )

            with status("adding slew constraints"):
                order_vars = {}  # adaptive exposure time only
                for mission in network:
                    slew_i, slew_j = slew_indices[mission.name]
                    if adaptive_exptime:
                        windows = observable_intervals[mission.name]
                        order_vars[mission.name] = add_slew_constraints(
                            model,
                            time_field_visit_vars[mission.name],
                            field_vars[mission.name],
                            exptime_field_vars[mission.name],
                            exptime_field_max_s[mission.name],
                            [iv[0, 0] for iv in windows],
                            [iv[-1, 1] for iv in windows],
                            slew_i,
                            slew_j,
                            slew_time_s[mission.name],
                        )
                        continue

                    # Zero or less unless both fields are observed, which relaxes
                    # the constraint away for any pair that is not.
                    both_observed = (
                        field_vars[mission.name][slew_i]
                        + field_vars[mission.name][slew_j]
                        - 1
                    )

                    # Two observations also clear each other by the slew itself.
                    def _spacing(exptimes):
                        return (
                            slew_time_s[mission.name][np.newaxis, :]
                            + exptimes[:, np.newaxis]
                        ) * both_observed[np.newaxis, :]

                    rhs = rhs_within = _spacing(
                        params[mission.name].visit_exptime_min_s
                    )
                    rhs_after = _spacing(
                        params[mission.name].mean_consecutive_exptime_s
                    )

                    p, q = full_indices(visits)
                    rhs = _spacing(
                        0.5
                        * (
                            params[mission.name].visit_exptime_min_s[p]
                            + params[mission.name].visit_exptime_min_s[q]
                        )
                    )
                    model.add_constraints_(
                        model.abs(
                            time_field_visit_vars[mission.name][
                                slew_i, p[:, np.newaxis]
                            ]
                            - time_field_visit_vars[mission.name][
                                slew_j, q[:, np.newaxis]
                            ]
                        )
                        >= rhs
                    )

            with status("adding coverage constraints"):
                if adaptive_exptime:
                    # One variable for each telescope that can detect the source
                    # in a pixel; at most one of them counts.
                    exptime_global_s = {
                        name: exptime_s[all_pixels_global]
                        for name, exptime_s in exptime_pixel_s.items()
                    }
                    depth_args = (
                        model,
                        footprints_global,
                        field_vars,
                        exptime_field_vars,
                        exptime_field_max_s,
                        exptime_global_s,
                        np.asarray(skymap_flat_global["PROB"]),
                    )
                    if appmag_dist:
                        # The magnitude of the source is uncertain: pixels are
                        # grouped by region, and `pixel_vars` are the weights of
                        # the points of the detection curves.
                        pixel_vars, detected_prob, curves = add_region_constraints(
                            *depth_args
                        )
                        print(f"detection curves: {len(curves)}")
                    else:
                        (
                            pixel_vars,
                            detection_pixels,
                            detection_missions,
                        ) = add_depth_constraints(*depth_args)
                else:
                    coverage_rhs = []
                    for p in range(n_pixels_global):
                        terms = [
                            field_vars[mission.name][f_idx]
                            for mission in network
                            for f_idx in pixels_to_fields_map_global[mission.name][p]
                        ]
                        coverage_rhs.append(
                            model.sum_vars_all_different(terms) if terms else 0
                        )
                    model.add_constraints_(pixel_vars <= coverage_rhs)
            # pixel_vars[p] = 1 iff at least one field of one mission observes it (pixel p)
            # pixel_vars[p] is a binary var so multiple missions can have filed_vars[m][f] = 1 on the same pix
            # but its probab will be counted only once -> if only pixel was observed once problem bc
            # diff telescopes have diff tiles sont we need overlapping of some tiles to have a maximum coverage

            with status("adding cuts"):
                n_capacity_cuts = {}
                for mission in network:
                    if capacity_cuts:
                        # How many of the fields fit in each stretch of time,
                        # counting the slews and the windows of the fields.
                        intervals = observable_intervals[mission.name]
                        slews = slew_time_s[mission.name]
                        begin_s = np.asarray([iv[:, 0].min() for iv in intervals])
                        end_s = np.asarray([iv[:, 1].max() for iv in intervals])
                        slew_min_s = slews.min() if len(slews) > 0 else 0.0
                        visit_exptimes_s = params[mission.name].visit_exptime_min_s
                        if adaptive_exptime and n_fields[mission.name] > 0:
                            visit_exptimes_s = np.full(
                                visits, exptime_field_min_s[mission.name].min()
                            )
                        cuts = find_capacity_cuts(
                            begin_s, end_s, visit_exptimes_s, slew_min_s, cadence_s
                        )
                        for fields, most in cuts:
                            model.add_user_cut_constraint(
                                model.sum_vars_all_different(
                                    field_vars[mission.name][fields]
                                )
                                <= most
                            )
                        n_capacity_cuts[mission.name] = len(cuts)
                        if adaptive_exptime:
                            # The same with the exposure time of each field.
                            energy = energy_cuts(
                                begin_s,
                                end_s,
                                exptime_field_min_s[mission.name],
                                exptime_field_max_s[mission.name],
                                slew_min_s,
                                visits,
                                cadence_s,
                            )
                            for on_exptime, on_field, bound in zip(*energy):
                                j = np.flatnonzero(on_exptime)
                                model.add_user_cut_constraint(
                                    model.scal_prod(
                                        list(exptime_field_vars[mission.name][j])
                                        + list(field_vars[mission.name][j]),
                                        on_exptime[j].tolist() + on_field[j].tolist(),
                                    )
                                    <= float(bound)
                                )
                            n_capacity_cuts[mission.name] += len(energy[2])
                    else:
                        model.add_user_cut_constraint(
                            model.sum_vars_all_different(field_vars[mission.name])
                            <= (
                                params[mission.name].deadline
                                - params[mission.name].delay
                            ).to_value(u.s)
                            / params[mission.name].visit_exptime_min_s.sum()
                        )
                if capacity_cuts:
                    print(
                        "capacity cuts: "
                        + ", ".join(f"{k}: {v}" for k, v in n_capacity_cuts.items())
                    )

            with status("adding objective function"):
                # At high resolution the probability of one pixel (about 1e-7 at
                # nside 512) is below CPLEX's optimality tolerance (1e-6): its
                # presolve then treats these pixels as worthless, and reports a
                # best bound below plans that it can itself find. Dividing by
                # the mean probability puts the coefficients around 1, so only
                # pixels below 1e-6 of the mean, at most 1e-6 of the total
                # probability, can be neglected. Reported values are in
                # probability units again (see `objective_scale`).
                prob = np.asarray(skymap_flat_global["PROB"], dtype=float)
                positive = prob[prob > 0]
                objective_scale = 1 / positive.mean() if len(positive) else 1.0
                model.objective_scale = objective_scale
                if cutoff is not None:
                    # The cutoff is a probability, the solver's bound is scaled.
                    model._lower_cutoff._cutoff = cutoff * objective_scale
                if adaptive_exptime:
                    prob = detected_prob if appmag_dist else prob[detection_pixels]
                model.maximize(
                    model.scal_prod_vars_all_different(
                        pixel_vars, objective_scale * prob
                    )
                )

        if has_model := (
            model.number_of_constraints + model.objective_expr.number_of_terms() > 0
        ):
            with status("solving MILP model"):
                if write_progress is not None:
                    model.add_progress_listener(recorder := ProgressDataRecorder())

                if (
                    write_model is not None
                ):  # allows to create a directory for the model file if it doesn't exist
                    Path(write_model.name).parent.mkdir(parents=True, exist_ok=True)
                    model.to_stream(write_model)

                if adaptive_exptime:
                    # With a variable exposure time, the solver needs long to
                    # find good plans by itself: start from a greedy plan.
                    slew_matrix_s = {}
                    for mission in network:
                        slew_i, slew_j = slew_indices[mission.name]
                        matrix = np.zeros((n_fields[mission.name],) * 2)
                        matrix[slew_i, slew_j] = slew_time_s[mission.name]
                        slew_matrix_s[mission.name] = matrix + matrix.T
                    plan_exptimes, plan_times, plan_prob = greedy_plan(
                        footprints_global,
                        observable_intervals,
                        slew_matrix_s,
                        exptime_global_s,
                        exptime_field_max_s,
                        {k: p.visit_exptime_min_s[0] for k, p in params.items()},
                        np.asarray(skymap_flat_global["PROB"], dtype=float),
                        visits,
                        cadence_s,
                    )
                    print("greedy plan:", plan_prob)
                    start = model.new_solution()
                    for name, exptimes in plan_exptimes.items():
                        # Any time in the windows suits a field that is not
                        # observed. The plan must be complete: CPLEX can fail to
                        # work out missing values, and then ignores the plan.
                        centers = np.where(
                            exptimes[:, np.newaxis] > 0,
                            plan_times[name],
                            np.reshape(
                                [iv[0, 0] for iv in observable_intervals[name]], (-1, 1)
                            ),
                        )
                        for variables, values in [
                            (field_vars[name], exptimes > 0),
                            (exptime_field_vars[name], exptimes),
                            (time_field_visit_vars[name].ravel(), centers.ravel()),
                        ]:
                            for var, value in zip(variables, values):
                                start.add_var_value(var, float(value))
                        for var, first, second in order_vars[name]:
                            start.add_var_value(
                                var, float(centers[first] > centers[second])
                            )
                    if appmag_dist:
                        counted, weights = region_start(
                            curves, detected_prob, plan_exptimes
                        )
                        for curve, value in zip(curves, counted):
                            start.add_var_value(curve[3], float(value))
                        for var, value in zip(pixel_vars, weights):
                            start.add_var_value(var, float(value))
                    else:
                        # Count each pixel for the first telescope that detects it.
                        counted = np.zeros(n_pixels_global, dtype=bool)
                        detected_by = {
                            name: detected_pixels(
                                {name: footprints_global[name]},
                                plan_exptimes,
                                exptime_global_s,
                                n_pixels_global,
                            )
                            for name in footprints_global
                        }
                        for var, pixel, name in zip(
                            pixel_vars, detection_pixels, detection_missions
                        ):
                            value = detected_by[name][pixel] and not counted[pixel]
                            counted[pixel] |= value
                            start.add_var_value(var, float(value))
                    model.add_mip_start(
                        start,
                        effort_level=EffortLevel.SolveMIP,
                        write_level=WriteLevel.AllVars,
                    )
                else:
                    # Observing nothing is always feasible: give it as a MIP start
                    # so that the solver has an incumbent from the start. Only the
                    # field and pixel variables are set; CPLEX completes the rest
                    # (observation times, interval choices).
                    empty_start = model.new_solution()
                    for var in pixel_vars:
                        empty_start.add_var_value(var, 0)
                    for mission in network:
                        for var in field_vars[mission.name]:
                            empty_start.add_var_value(var, 0)
                    model.add_mip_start(
                        empty_start,
                        effort_level=EffortLevel.SolveMIP,
                        write_level=WriteLevel.DiscreteVars,
                    )

                solution = model.solve()

                if solution is None:
                    print(
                        "No feasible solution was found before the solver stopped:",
                        model.solve_details.status,
                    )
                else:
                    plan_probability = solution.get_objective_value() / objective_scale
                    if adaptive_exptime:
                        # A solver that stops early can leave out pixels that its
                        # plan does detect.
                        found = plan_efficiency(
                            footprints_global,
                            {
                                name: solution.get_values(exptime_field_vars[name])
                                * (solution.get_values(field_vars[name]) >= 0.5)
                                for name in footprints_global
                            },
                            exptime_global_s,
                            n_pixels_global,
                            rtol=1e-6,
                        )
                        detected = float(
                            np.asarray(skymap_flat_global["PROB"], dtype=float) @ found
                        )
                        # The detection curves are approximate; the pixels are not.
                        plan_probability = (
                            detected if appmag_dist else max(plan_probability, detected)
                        )
                    print("objective:", plan_probability)
                    for m in network:
                        vals = np.asarray(solution.get_values(field_vars[m.name]))
                        print(
                            f"{m.name}: {int(vals.sum())} fields selected "
                            f"out of {n_fields[m.name]}"
                        )
        else:
            solution = None

        with status("writing results"):
            if write_progress is not None:
                QTable(
                    rows=[
                        # Back to probability units.
                        row._replace(
                            current_objective=row.current_objective / objective_scale,
                            best_bound=row.best_bound / objective_scale,
                        )
                        for row in (recorder.recorded if has_model else ())
                    ],
                    names=ProgressData._fields,
                    dtype=[int, bool, float, float, float, int, int, int, float, float],
                ).write(write_progress, format="ascii.ecsv", overwrite=True)

            meta_common = {
                "nside": nside,
                "time_step": time_step,
                "skymap": skymap.name,
                "event_time": event_time.isot,
                "visits": visits,
                "absmag_mean": absmag_mean,
                "absmag_stdev": absmag_stdev,
                "appmag_dist": appmag_dist,
                "snr": snr,
                "cutoff": cutoff,
                "mip_emphasis": mip_emphasis,
                "preselection_method": preselection_method,
                "capacity_cuts": capacity_cuts,
                "max_prob": max_prob,
                "max_area": max_area,
            }
            # NaN, not 0, when the solver stopped without any solution, so that
            # it cannot be mistaken for "nothing observable" (see also
            # meta["solution_status"]).
            if solution is not None:
                objective_value = plan_probability
            elif has_model:
                objective_value = np.nan
            else:
                objective_value = 0.0
            tables = {}
            for mission in network:
                tables[mission.name] = build_mission_table(
                    mission_name=mission.name,
                    mission_obj=mission,
                    field_vars=field_vars,
                    time_field_visit_vars=time_field_visit_vars,
                    n_fields=n_fields,
                    target_coords=target_coords,
                    rolls=rolls,
                    field_ids=field_ids,
                    visit_bandpasses=params[mission.name].visit_bandpasses,
                    solution=solution,
                    visits=visits,
                    visit_exptime_min_s=params[mission.name].visit_exptime_min_s,
                    obstimes=obstimes[mission.name],
                    deadline=params[mission.name].deadline,
                    delay=params[mission.name].delay,
                    meta_common=meta_common,
                    objective_value=objective_value,
                    model=model,
                    has_model=has_model,
                    exptime_field_vars=(
                        exptime_field_vars if adaptive_exptime else None
                    ),
                    skygrid=params[mission.name].skygrid,
                    max_fields=params[mission.name].max_fields,
                    exptime_min=params[mission.name].exptime_min,
                    exptime_max=params[mission.name].exptime_max,
                )

            for mission_name, table in tables.items():
                if capacity_cuts:
                    # Number of capacity cuts given to the solver.
                    table.meta["capacity_cuts"] = n_capacity_cuts[mission_name]
                if preselection_diag is not None:
                    table.meta["preselection"] = preselection_diag
                table.write(
                    f"{schedule}_{mission_name}.ecsv",
                    format="ascii.ecsv",
                    overwrite=True,
                )
