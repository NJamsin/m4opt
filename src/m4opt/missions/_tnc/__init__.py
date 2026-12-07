from importlib import resources

import numpy as np
from astropy import units as u
from astropy.coordinates import EarthLocation, SkyCoord
from regions import RectangleSkyRegion

from ... import skygrid
from ...constraints import (
    AirmassConstraint,
    AltitudeConstraint,
    AtNightConstraint,
    MoonSeparationConstraint,
    DeclinationConstraint,
)
from ...dynamics import EigenAxisSlew
from ...observer import EarthFixedObserverLocation
from ...synphot import Detector
from ...synphot.background import SkyBackground, ZodiacalBackground
from .._core import Mission
from .._tre.data.clear import tre_clear

tnc = Mission(
    name="tnc",
    fov=RectangleSkyRegion(
        center=SkyCoord(0 * u.deg, 0 * u.deg), width=4.15 * u.deg, height=4.15 * u.deg
    ),
    constraints=(
        AirmassConstraint(2.5)
        & AltitudeConstraint(20 * u.deg, 85 * u.deg)
        & DeclinationConstraint(40 * u.deg, -90 * u.deg)
        & AtNightConstraint.twilight_astronomical()
        & MoonSeparationConstraint(30 * u.deg)
    ),
    observer_location=EarthFixedObserverLocation(
        EarthLocation.from_geodetic(
            lon=165.861 * u.deg, 
            lat=-21.8197 * u.deg, 
            height=30 * u.m
        )
    ),
    skygrid={
        "sinusoidal": skygrid.sinusoidal((4.15 * u.deg) ** 2),
    },
    slew=EigenAxisSlew(  # check the values because I am not sure they are correct
        max_angular_velocity=60 * u.deg / u.s,
        max_angular_acceleration=120 * u.deg / u.s**2,
        settling_time=7 * u.s,  # to include readout
    ),
    detector=Detector( 
        area=np.pi * np.square(0.5 * 36 * u.cm), # 4 18cm optical tubes, covering the same field resulting in a effective size of 36cm
        plate_scale=(4.15 * u.deg / 4096) ** 2, # computed from the registered FOV considering the camera resolution
        read_noise=4.13,
        dark_noise=1.97 * u.Hz,
        gain=1,
        background=SkyBackground.high() + ZodiacalBackground(),
        bandpasses={"tnc_clear": tre_clear},
    ),
)
tnc.__doc__ = r"""TAROT TNC (Nouvelle-Calédonie).

TAROT (Télescope à action rapide pour les objets transitoires) 
is an automated telescope network located at different sites around 
the world with automated observations (without human interaction):footcite:`https://grandma.ijclab.in2p3.fr/observatories/tarot/`. 

Note
----
Telescope and detector parameters are from
`Boër et al. (2017) <https://conference.sdo.esoc.esa.int/proceedings/sdc7/paper/382>`_.
and A. Klotz (IRAP).

References
----------
.. footbibliography::
"""