from importlib import resources

import numpy as np
from astropy import units as u
from astropy.io import ascii
from synphot import SpectralElement
from synphot.models import Empirical1D

# Build a realistic clear filter for TRE based on tabulated Al mirror reflectance and camera QE
data = ascii.read(resources.files(__package__) / "QE.dat")

lam = data["lambda_nm"] * u.nm
qe = data["QE_KL4040_%"] / 100  # TRE camera is a FLI Kepler 4040
r_Al = (
    data["R_Al_%"] / 100
)  # reflectance of a naked (evaporated) Al mirror - normal incidence

# Throughput = QE * Reflectance**2 * efficiency factor
# Reflectance**2 because light is reflected 2 times before reaching the CCD by design
# efficiency factor to account for field corrector + wear
throughput = qe * r_Al**2 * 0.95

# Zero on the edges
lam = np.concatenate([[lam[0].value - 10], lam.value, [lam[-1].value + 10]]) * u.nm
throughput = np.concatenate([[0], throughput, [0]])

tre_clear = SpectralElement(
    Empirical1D, points=lam, lookup_table=throughput, fill_value=0
)
