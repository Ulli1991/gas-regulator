"""Physical constants (CGS) and the fixed background cosmology.

This is the only place these numbers are defined. The cosmology is not a model
parameter: the analytic age(z) relation in ``cosmology.py`` assumes flat LCDM
with these values.
"""

# Physical constants (CGS)
G = 6.674e-8            # cm^3 g^-1 s^-2
K_B = 1.381e-16         # erg K^-1
M_P = 1.673e-24         # g
M_SUN = 1.989e33        # g
PARSEC = 3.086e18       # cm
KPC = 1e3 * PARSEC      # cm
C_LIGHT = 2.998e10      # cm / s
YEAR = 3.154e7          # s
GYR = 1e9 * YEAR        # s
KM = 1e5                # cm

# Mean particle masses
MU = 0.6 * M_P                 # per particle, ionised gas
MU_P23 = 0.59 * M_P            # per particle, as in Pandya+23
MU_H = (1.0 / 0.75) * M_P      # per hydrogen atom (n_H = rho / MU_H)

# Solar metal mass fraction
Z_SUN = 0.0134

# Flat LCDM
H0_KMS_MPC = 70.0
OMEGA_M = 0.3
OMEGA_L = 0.7
H0 = H0_KMS_MPC * 1e5 / (1e6 * PARSEC)    # s^-1
