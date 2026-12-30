import inspect
import shlex
import sys
import tomllib
import warnings
from pathlib import Path
from types import SimpleNamespace, UnionType
from typing import Annotated, Union, get_args, get_origin

import numpy as np
import typer
from astropy import units as u
from astropy.coordinates import ICRS, SkyCoord
from astropy.table import QTable, vstack
from astropy.time import Time
from astropy_healpix import HEALPix
from docplex.mp.constants import EffortLevel, WriteLevel
from docplex.mp.progress import ProgressData, ProgressDataRecorder
from ligo.skymap.bayestar import rasterize
from ligo.skymap.io import read_sky_map
from pydantic import TypeAdapter
from typer._click.exceptions import UsageError

from m4opt import __version__
from m4opt import networks as net
from m4opt._cli.core import app
from m4opt.dynamics import nominal_roll
from m4opt.fov import footprint_healpix
from m4opt.milp import Model
from m4opt.observer import EarthFixedObserverLocation
from m4opt.utils.console import progress, status
from m4opt.utils.numpy import clump_nonzero_inclusive, full_indices

from ._skymap_cut import region_mask
from ._types import PhysicalQuantity
from .schedule import invert_footprints

"""
Implementation of a multiple missions scheduler using a network class.
"""


# Warn about a plan that observes fields for less than this probability.
NEGLIGIBLE_PROBABILITY = 1e-3


# Helper class/functions to have different configurations for each mission of the network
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
    except (TypeError, ValueError) as e:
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
            import yaml  # type: ignore[import-untyped]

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


def remap_footprints(footprints, pixel_map):
    return [pixel_map[footprint] for footprint in footprints]


def prepare_visit_configuration(visits, bandpass, exptime_min):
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
    mission_obj,  # Mission instance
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
    visit_exptime_min_s,
    obstimes,
    deadline,
    delay,
    meta_common,  # common val for all missions
    objective_value,
    model,
    has_model,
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
        exptime_field_values = np.tile(visit_exptime_min_s, (nf, 1))

    # per mission table
    idx = np.flatnonzero(field_values)
    n_obs = idx.size * visits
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
        },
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
            "option to cycle through several exposure times on successive visits; "
            "a single value applies to every visit",
        ),
    ] = (30 * u.s,),  # type: ignore[assignment]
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
    bandpass: Annotated[
        list[str] | None,
        PerMission(),
        typer.Option(
            help="Name of detector bandpass, the same for all of the visits of a "
            "mission. Use --config to give each mission its own bandpass",
        ),
    ] = None,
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
    network: Annotated[
        net.Network,
        typer.Option(
            "--network",
            help="Network of telescopes to use for the scheduler.",
            show_default="ground",
        ),
    ] = net.ground,
):
    r"""
    Generate an observing plan for a sky map with a network of telescopes.

    This is the equivalent of `m4opt schedule` for all of the missions of a network, with a fixed exposure time only. It writes one schedule for each mission, `SCHEDULE_<mission>.ecsv`.

    ### Preselection:
    As in `m4opt schedule`, the `--max-fields` most probable fields are selected for each mission, independently of the other missions: the fields of different missions can overlap.

    ### Constraints:
    - Field of regard, cadence, slew: the same as in `m4opt schedule`, for each mission. Their number grows linearly with the number of missions.
    - Coverage: the pixels are shared by all of the missions.
    - Each mission can use only one bandpass, because the time to exchange the filter is not in the model yet.

    ### Configuration:
    A `.yaml/yml/toml`configuration file can be passed as an option to the CLI to specify per missions parameters. The parameters declared in the configuration file will override the CLI options.
    Supported parameters are:
    - `exptime_min`
    - `skygrid`
    - `delay`
    - `deadline`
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
    for name, p in params.items():
        # FIXME: the filter exchange time is not in the model yet.
        if len(set(p.visit_bandpasses)) > 1:
            raise UsageError(
                f"Only one bandpass is supported for each mission ({name})."
            )
    if all(p.max_fields <= 0 for p in params.values()):
        warnings.warn(
            "max_fields = 0 for every mission of the network: the schedules will be empty."
        )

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

            # Discard fields that are not observable, and all the fields of a
            # mission disabled with max_fields = 0.
            good = np.asarray(
                [
                    len(intervals) > 0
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
        global_good_pixels = {}  # unique pixel var for multiple mission
        footprints = {}
        n_fields = {}
        n_pixels = {}
        skymap_flat_full = skymap_flat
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

            # Consider only the fields that overlap the region given by
            # --max-prob/--max-area.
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

        for mission in network:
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
        "n_pixels_global < local maximum : bug encountered in the pixel union"
    )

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

    # do the MILP model
    with Model(
        timelimit=timelimit, jobs=jobs, memory=memory, lowercutoff=cutoff
    ) as model:
        with status("assembling MILP model"):
            pixel_vars = model.binary_vars(n_pixels_global)

            field_vars = {}
            time_field_visit_vars = {}
            for mission in network:
                field_vars[mission.name] = model.binary_vars(n_fields[mission.name])
                time_field_visit_vars[mission.name] = model.continuous_vars(
                    (n_fields[mission.name], visits),
                )

            # Add constraints on observability windows for each field
            with status("adding field of regard constraints"):
                for mission in network:
                    for time_visit_vars, exptime, intervals in zip(
                        time_field_visit_vars[mission.name],
                        np.tile(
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
                            >= np.multiply.outer(
                                field_vars[mission.name],
                                cadence_s
                                + params[mission.name].mean_consecutive_exptime_s,
                            )
                        )

            with status("adding slew constraints"):
                for mission in network:
                    slew_i, slew_j = slew_indices[mission.name]

                    # Zero or less unless both fields are observed, which relaxes
                    # the constraint away for any pair that is not.
                    both_observed = (
                        field_vars[mission.name][slew_i]
                        + field_vars[mission.name][slew_j]
                        - 1
                    )

                    # Two observations also clear each other by the slew itself.
                    p, q = full_indices(visits)
                    exptimes = 0.5 * (
                        params[mission.name].visit_exptime_min_s[p]
                        + params[mission.name].visit_exptime_min_s[q]
                    )
                    rhs = (
                        slew_time_s[mission.name][np.newaxis, :]
                        + exptimes[:, np.newaxis]
                    ) * both_observed[np.newaxis, :]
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
            # A pixel can be in observed fields of several missions, but its
            # probability counts only once.

            with status("adding cuts"):
                for mission in network:
                    model.add_user_cut_constraint(
                        model.sum_vars_all_different(field_vars[mission.name])
                        <= (
                            params[mission.name].deadline - params[mission.name].delay
                        ).to_value(u.s)
                        / params[mission.name].visit_exptime_min_s.sum()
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
                "absmag_mean": None,
                "snr": None,
                "cutoff": cutoff,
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
                    skygrid=params[mission.name].skygrid,
                    max_fields=params[mission.name].max_fields,
                    exptime_min=params[mission.name].exptime_min,
                )

            for mission_name, table in tables.items():
                table.write(
                    f"{schedule}_{mission_name}.ecsv",
                    format="ascii.ecsv",
                    overwrite=True,
                )

    n_observations = sum(
        np.count_nonzero(table["action"] == "observe") for table in tables.values()
    )
    if n_observations > 0 and objective_value < NEGLIGIBLE_PROBABILITY:
        warnings.warn(
            f"The plan is almost useless: {n_observations} observations for a "
            f"total probability of {objective_value:.1e}. Most of the sky map is "
            "probably not observable, or the source is too faint."
        )
