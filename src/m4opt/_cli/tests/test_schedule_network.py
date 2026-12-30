from importlib import resources

import numpy as np
import pytest
from astropy import units as u
from astropy.table import QTable

from ... import networks
from .. import app
from ..schedule_network import (
    _per_mission_spec,
    load_config,
    resolve_params,
    schedule_network,
)
from . import data


@pytest.fixture
def fits_path():
    with resources.path(data, "800.fits") as path:
        yield str(path)


def test_schedule_network_writes_a_schedule_for_each_mission(
    tmp_path, fits_path, run_cli
):
    config_path = tmp_path / "schedule.toml"
    config_path.write_text(
        '[default]\nskygrid = "sinusoidal"\nmax_fields = 1\n',
        encoding="utf-8",
    )
    schedule_path = tmp_path / "schedule"

    result = run_cli(
        app,
        "schedule-network",
        fits_path,
        schedule_path,
        "--config",
        config_path,
        "--network=ground",
        "--nside=16",
        "--deadline=24hour",
        "--time-step=1hour",
        "--timelimit=15s",
        "--exptime-min=60s",
    )

    assert result.exit_code == 0
    for name in ("ztf", "rubin"):
        table = QTable.read(tmp_path / f"schedule_{name}.ecsv")
        assert len(table) == 1
        assert table["action"][0] == "observe"
        assert table.meta["args"]["mission"] == name


@pytest.mark.parametrize(
    ["delay", "deadline", "negligible"],
    [["1100min", "1165min", True], ["0h", "24h", False]],
)
def test_warning_if_the_plan_has_a_negligible_probability(
    tmp_path, fits_path, run_cli, recwarn, delay, deadline, negligible
):
    """During the first window, the source is not observable by ZTF nor Rubin."""
    result = run_cli(
        app,
        "schedule-network",
        fits_path,
        tmp_path / "schedule",
        "--network=ground",
        "--skygrid=sinusoidal",
        "--nside=32",
        f"--delay={delay}",
        f"--deadline={deadline}",
        "--time-step=10min",
        "--exptime-min=60s",
        "--max-fields=5",
        "--timelimit=15s",
    )

    assert result.exit_code == 0
    objective = QTable.read(tmp_path / "schedule_rubin.ecsv").meta["objective_value"]
    assert (objective < 1e-3) == negligible
    assert any("almost useless" in str(w.message) for w in recwarn) == negligible


def test_schedule_network_is_registered(run_cli):
    result = run_cli(app, "schedule-network", "--help")

    assert result.exit_code == 0
    assert "--network" in result.output
    assert "ground" in result.output


def test_per_mission_config_overrides_defaults(tmp_path):
    config_path = tmp_path / "schedule.toml"
    config_path.write_text(
        "[default]\nmax_fields = 3\n[rubin]\nmax_fields = 2\n",
        encoding="utf-8",
    )
    spec = _per_mission_spec(schedule_network)
    config = load_config(config_path, networks.ground, spec)
    cli_values = {
        "exptime_min": [30 * u.s],
        "skygrid": None,
        "delay": 0 * u.day,
        "deadline": 1 * u.day,
        "exptime_max": np.inf * u.s,
        "bandpass": None,
        "max_fields": 50,
    }

    params = resolve_params(networks.ground, config, spec, cli_values, visits=1)

    assert params["rubin"].max_fields == 2
    assert params["ztf"].max_fields == 3
