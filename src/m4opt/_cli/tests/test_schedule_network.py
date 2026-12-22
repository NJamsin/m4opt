from pathlib import Path

import numpy as np
import pytest
from astropy import units as u
from astropy.table import QTable
from click import UsageError

from ... import networks
from .. import app
from ..schedule_network import (
    _per_mission_spec,
    load_config,
    prepare_visit_configuration,
    resolve_params,
    schedule_network,
)


def test_schedule_network_writes_a_schedule_for_each_mission(tmp_path, run_cli):
    config_path = tmp_path / "schedule.toml"
    config_path.write_text(
        '[default]\nskygrid = "sinusoidal"\nmax_fields = 1\n',
        encoding="utf-8",
    )
    schedule_path = tmp_path / "schedule"
    skymap_path = Path(__file__).parent / "data" / "800.fits"

    result = run_cli(
        app,
        "schedule-network",
        skymap_path,
        schedule_path,
        "--config",
        config_path,
        "--network=tarot",
        "--nside=16",
        "--deadline=24hour",
        "--time-step=1hour",
        "--timelimit=15s",
        "--exptime-min=60s",
        "--no-appmag-dist",
    )

    assert result.exit_code == 0
    for name in ("tre", "tca", "tch"):
        table = QTable.read(tmp_path / f"schedule_{name}.ecsv")
        assert len(table) == 1
        assert table["action"][0] == "observe"
        assert table.meta["args"]["mission"] == name


def test_schedule_network_is_registered(run_cli):
    result = run_cli(app, "schedule-network", "--help")

    assert result.exit_code == 0
    assert "--network" in result.output
    assert "tarot" in result.output


def test_per_mission_config_overrides_defaults(tmp_path):
    config_path = tmp_path / "schedule.toml"
    config_path.write_text(
        '[default]\nmax_fields = 3\nskygrid = "sinusoidal"\n\n[tca]\nmax_fields = 2\n',
        encoding="utf-8",
    )
    spec = _per_mission_spec(schedule_network)
    config = load_config(config_path, networks.tarot, spec)
    cli_values = {
        "exptime_min": [30 * u.s],
        "skygrid": None,
        "delay": 0 * u.day,
        "deadline": 1 * u.day,
        "exptime_max": np.inf * u.s,
        "bandpass": None,
        "max_fields": 50,
    }

    params = resolve_params(networks.tarot, config, spec, cli_values, visits=1)

    assert params["tca"].max_fields == 2
    assert params["tre"].max_fields == 3
    assert params["tca"].skygrid == "sinusoidal"
    assert params["tch"].skygrid == "sinusoidal"


def test_visit_configuration_cycles_bandpasses_and_exposure_times():
    bands, exposure_times = prepare_visit_configuration(
        visits=3,
        bandpass=["g", "r"],
        exptime_min=[30 * u.s, 60 * u.s],
    )

    assert bands == ["g", "r", "g"]
    np.testing.assert_array_equal(exposure_times, [30, 60, 30])


@pytest.mark.parametrize(
    "visits, bandpass, exptime_min, message",
    [
        (0, ["g"], [30 * u.s], "at least one"),
        (1, ["g"], [], "minimum exposure time"),
    ],
)
def test_visit_configuration_rejects_invalid_input(
    visits, bandpass, exptime_min, message
):
    with pytest.raises(UsageError, match=message):
        prepare_visit_configuration(visits, bandpass, exptime_min)


def run_tight_window(run_cli, tmp_path, *options):
    """TAROT on 800.fits for 15 minutes: Calern fits 13 exposures of 60 s, not
    the 15 that the window alone allows."""
    tmp_path.mkdir()
    schedule_path = tmp_path / "schedule"
    result = run_cli(
        app,
        "schedule-network",
        Path(__file__).parent / "data" / "800.fits",
        schedule_path,
        "--network=tarot",
        "--skygrid=sinusoidal",
        "--bandpass=r",
        "--delay=1150min",
        "--deadline=1165min",
        "--time-step=1min",
        "--exptime-min=60s",
        "--nside=32",
        "--max-fields=30",
        "--no-appmag-dist",
        *options,
    )
    assert result.exit_code == 0
    return QTable.read(tmp_path / "schedule_tca.ecsv")


def test_capacity_cuts_prove_a_tight_window_optimal(tmp_path, run_cli):
    with_cuts = run_tight_window(run_cli, tmp_path / "with", "--timelimit=60s")
    without = run_tight_window(
        run_cli, tmp_path / "without", "--timelimit=3s", "--no-capacity-cuts"
    )

    assert with_cuts.meta["solution_status"].startswith("integer optimal")
    assert with_cuts.meta["capacity_cuts"] >= 1
    assert with_cuts.meta["args"]["capacity_cuts"]
    assert np.sum(with_cuts["action"] == "observe") == 13
    # The cuts exclude no plan: the plan without them is no better.
    # Up to the tolerances of the solver.
    assert without.meta["objective_value"] <= with_cuts.meta["objective_value"] + 1e-6
    assert "capacity_cuts" not in without.meta


def run_two_visits(run_cli, tmp_path, cadence, max_fields=10):
    """TAROT on 800.fits for 65 minutes, two visits per field."""
    schedule_path = tmp_path / "schedule"
    result = run_cli(
        app,
        "schedule-network",
        Path(__file__).parent / "data" / "800.fits",
        schedule_path,
        "--network=tarot",
        "--skygrid=sinusoidal",
        "--bandpass=r",
        "--delay=1100min",
        "--deadline=1165min",
        "--time-step=1min",
        "--exptime-min=60s",
        "--nside=32",
        f"--max-fields={max_fields}",
        "--visits=2",
        f"--cadence={cadence}",
        "--timelimit=60s",
        "--no-appmag-dist",
    )
    assert result.exit_code == 0
    return {
        name: QTable.read(tmp_path / f"schedule_{name}.ecsv")
        for name in ("tre", "tca", "tch", "tnc")
    }


def test_visits_of_a_field_are_separated_by_the_cadence(tmp_path, run_cli):
    tables = run_two_visits(run_cli, tmp_path, "20min")

    n_fields = 0
    for table in tables.values():
        observed = table[table["action"] == "observe"]
        for field_id in np.unique(observed["field_id"]):
            visits = observed[observed["field_id"] == field_id]
            starts = np.sort((visits["start_time"] - visits["start_time"][0]).to(u.s))
            assert len(starts) == 2
            # The second visit starts at least the cadence after the end of
            # the first (1 s of slack for the rounding of the times).
            assert starts[1] - starts[0] >= 20 * u.min + 60 * u.s - 1 * u.s
            n_fields += 1
    assert n_fields > 1


def test_no_field_when_the_cadence_does_not_fit(tmp_path, run_cli):
    tables = run_two_visits(run_cli, tmp_path, "2hour")

    for table in tables.values():
        assert np.sum(table["action"] == "observe") == 0


def test_the_cadence_bounds_the_fields_in_a_tight_window(tmp_path, run_cli):
    """With 40 min between the visits, all of the first visits must end 41 min
    before the end of the 65 min window: 22 fields of tca fit, not the 31 that
    the exposure and slew times alone would allow. With the cuts, the solver
    proves its plan optimal (without them, it does not within a minute)."""
    tables = run_two_visits(run_cli, tmp_path, "40min", max_fields=40)
    tca = tables["tca"]
    assert tca.meta["solution_status"].startswith("integer optimal")
    assert tca.meta["capacity_cuts"] >= 1
    observed = tca[tca["action"] == "observe"]
    # Several optimal plans: some fields add no probability.
    assert len(np.unique(observed["field_id"])) <= 22
