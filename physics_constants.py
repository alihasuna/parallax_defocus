"""
physics_constants.py

Centralized physical constants and crystallographic data for electron microscopy.
All values in SI units with documented sources and uncertainties.

Author: Enhanced Parallax Pipeline
Date: 2026-02-08
"""

import numpy as np
from typing import Dict, Tuple, NamedTuple
from dataclasses import dataclass


# =============================================================================
# FUNDAMENTAL CONSTANTS (CODATA 2018)
# =============================================================================

# Electron rest mass energy
M0_KEV = 510.99895000  # keV (exact in 2019 SI)
M0_EV = M0_KEV * 1e3   # eV

# Planck constant
H_EV_S = 4.135667696e-15  # eV·s

# Speed of light
C_M_S = 299792458.0  # m/s (exact)

# Elementary charge
E_COULOMB = 1.602176634e-19  # C (exact in 2019 SI)

# Planck constant times c
HC_EV_M = H_EV_S * C_M_S  # eV·m = 1.23984198e-6


# =============================================================================
# ELECTRON WAVELENGTH
# =============================================================================

def electron_wavelength_m(energy_keV: float) -> float:
    """
    Calculate relativistic electron wavelength.
    
    Uses the de Broglie relation with relativistic momentum:
    
        λ = h·c / √[E·(E + 2m₀c²)]
        
    where E = kinetic energy, m₀c² = rest mass energy.
    
    Args:
        energy_keV: Kinetic energy in keV
        
    Returns:
        Wavelength in meters
        
    Examples:
        >>> electron_wavelength_m(200)  # 200 keV
        2.5079e-12  # ~2.51 pm
        
        >>> electron_wavelength_m(20)   # 20 keV  
        8.5886e-12  # ~8.59 pm
        
    Reference:
        Kirkland, "Advanced Computing in Electron Microscopy", Eq. 2.5
    """
    E_keV = float(energy_keV)
    E_eV = E_keV * 1e3
    
    # Relativistic momentum: p = √[E(E + 2m₀c²)] / c
    # de Broglie: λ = h/p = hc / √[E(E + 2m₀c²)]
    wavelength_m = HC_EV_M / np.sqrt(E_eV * (E_eV + 2 * M0_EV))
    
    return wavelength_m


def electron_wavelength_pm(energy_keV: float) -> float:
    """Electron wavelength in picometers."""
    return electron_wavelength_m(energy_keV) * 1e12


def electron_wavelength_A(energy_keV: float) -> float:
    """Electron wavelength in Angstroms."""
    return electron_wavelength_m(energy_keV) * 1e10


# =============================================================================
# CRYSTALLOGRAPHIC D-SPACINGS FOR CALIBRATION
# =============================================================================

@dataclass
class CrystalReflection:
    """A crystallographic reflection for ring calibration."""
    material: str
    hkl: Tuple[int, int, int]
    d_spacing_nm: float
    d_spacing_A: float
    structure: str  # 'fcc', 'bcc', 'diamond', etc.


# Common calibration materials
CALIBRATION_RINGS: Dict[str, Dict[str, CrystalReflection]] = {
    # =========================================================================
    # GOLD (Au) - FCC, a = 0.40782 nm
    # Most common calibration standard
    # =========================================================================
    "Au": {
        "111": CrystalReflection("Au", (1,1,1), 0.2355, 2.355, "fcc"),
        "200": CrystalReflection("Au", (2,0,0), 0.2039, 2.039, "fcc"),
        "220": CrystalReflection("Au", (2,2,0), 0.1442, 1.442, "fcc"),
        "311": CrystalReflection("Au", (3,1,1), 0.1230, 1.230, "fcc"),
        "222": CrystalReflection("Au", (2,2,2), 0.1177, 1.177, "fcc"),
        "400": CrystalReflection("Au", (4,0,0), 0.1020, 1.020, "fcc"),
    },
    
    # =========================================================================
    # ALUMINUM (Al) - FCC, a = 0.40495 nm
    # =========================================================================
    "Al": {
        "111": CrystalReflection("Al", (1,1,1), 0.2338, 2.338, "fcc"),
        "200": CrystalReflection("Al", (2,0,0), 0.2025, 2.025, "fcc"),
        "220": CrystalReflection("Al", (2,2,0), 0.1432, 1.432, "fcc"),
    },
    
    # =========================================================================
    # SILICON (Si) - Diamond cubic, a = 0.54309 nm
    # =========================================================================
    "Si": {
        "111": CrystalReflection("Si", (1,1,1), 0.3135, 3.135, "diamond"),
        "220": CrystalReflection("Si", (2,2,0), 0.1920, 1.920, "diamond"),
        "311": CrystalReflection("Si", (3,1,1), 0.1637, 1.637, "diamond"),
        "400": CrystalReflection("Si", (4,0,0), 0.1358, 1.358, "diamond"),
    },
    
    # =========================================================================
    # PLATINUM (Pt) - FCC, a = 0.39242 nm
    # =========================================================================
    "Pt": {
        "111": CrystalReflection("Pt", (1,1,1), 0.2265, 2.265, "fcc"),
        "200": CrystalReflection("Pt", (2,0,0), 0.1962, 1.962, "fcc"),
        "220": CrystalReflection("Pt", (2,2,0), 0.1387, 1.387, "fcc"),
    },
    
    # =========================================================================
    # COPPER (Cu) - FCC, a = 0.36150 nm
    # =========================================================================
    "Cu": {
        "111": CrystalReflection("Cu", (1,1,1), 0.2087, 2.087, "fcc"),
        "200": CrystalReflection("Cu", (2,0,0), 0.1808, 1.808, "fcc"),
        "220": CrystalReflection("Cu", (2,2,0), 0.1278, 1.278, "fcc"),
    },
    
    # =========================================================================
    # AMORPHOUS CARBON - approximate first peak position
    # Note: Amorphous carbon has broad halos, not sharp rings. The "d-spacing"
    # is the position of the first intensity maximum (graphite-like spacing).
    # Use with caution - less precise than crystalline standards.
    # =========================================================================
    "C_amorphous": {
        "first": CrystalReflection("C_amorphous", (0,0,1), 0.340, 3.40, "amorphous"),
        "second": CrystalReflection("C_amorphous", (0,0,2), 0.200, 2.00, "amorphous"),
    },
}


def get_ring_angle_mrad(
    d_spacing_nm: float,
    energy_keV: float
) -> float:
    """
    Calculate the scattering angle for a diffraction ring.
    
    For electron diffraction calibration, the detector ring radius corresponds
    to the scattering semi-angle alpha (between transmitted and diffracted beams),
    not the Bragg angle theta_B.

    With |g| = 1/d and small-angle geometry:
        alpha ~= lambda * |g| = lambda / d

    We use the exact form:
        alpha = arcsin(lambda / d)
    
    Args:
        d_spacing_nm: Crystal d-spacing in nanometers
        energy_keV: Beam energy in keV
        
    Returns:
        Scattering semi-angle in mrad
    """
    wavelength_nm = electron_wavelength_m(energy_keV) * 1e9
    
    # Exact relation for ring radius calibration
    sin_theta = wavelength_nm / d_spacing_nm
    
    if abs(sin_theta) > 1.0:
        raise ValueError(
            f"Invalid geometry: λ/d = {sin_theta:.4f} > 1. "
            f"Check d-spacing ({d_spacing_nm} nm) and energy ({energy_keV} keV)."
        )
    
    theta_rad = np.arcsin(sin_theta)
    theta_mrad = theta_rad * 1000
    
    return theta_mrad


def calibrate_qspace_from_ring(
    ring_radius_px: float,
    d_spacing_nm: float,
    energy_keV: float
) -> float:
    """
    Calibrate reciprocal space using a known diffraction ring.
    
    Q_pixel_size [mrad/px] = ring_angle [mrad] / ring_radius [px]
    
    Args:
        ring_radius_px: Measured ring radius in pixels
        d_spacing_nm: Crystal d-spacing in nanometers
        energy_keV: Beam energy in keV
        
    Returns:
        Q pixel size in mrad/pixel
    """
    ring_angle_mrad = get_ring_angle_mrad(d_spacing_nm, energy_keV)
    q_pixel_size = ring_angle_mrad / ring_radius_px
    
    return q_pixel_size


# =============================================================================
# MEAN INNER POTENTIALS (for phase contrast)
# =============================================================================

MEAN_INNER_POTENTIALS: Dict[str, float] = {
    # Values in Volts (V)
    "Si": 12.0,      # Silicon
    "Au": 21.5,      # Gold
    "Al": 12.4,      # Aluminum
    "Cu": 23.5,      # Copper
    "C_amorphous": 10.0,  # Amorphous carbon
    "SiO2": 10.6,    # Silicon dioxide
    "SiNx": 18.0,    # Silicon nitride (approx)
}


# =============================================================================
# UNIT CONVERSIONS
# =============================================================================

def angstrom_to_nm(value_A: float) -> float:
    """Convert Angstroms to nanometers."""
    return value_A / 10.0


def nm_to_angstrom(value_nm: float) -> float:
    """Convert nanometers to Angstroms."""
    return value_nm * 10.0


def mrad_to_deg(value_mrad: float) -> float:
    """Convert milliradians to degrees."""
    return np.degrees(value_mrad / 1000.0)


def deg_to_mrad(value_deg: float) -> float:
    """Convert degrees to milliradians."""
    return np.radians(value_deg) * 1000.0


# =============================================================================
# DEFOCUS SIGN CONVENTION
# =============================================================================

"""
DEFOCUS SIGN CONVENTION (py4DSTEM / Kirkland)
==============================================

In the py4DSTEM Parallax aberration fitting:
    - C1 is the aberration coefficient (positive for underfocus)
    - Physical defocus dF = -C1
    
Physical interpretation:
    - dF > 0 (overfocus):  Probe crossover is ABOVE sample plane
    - dF < 0 (underfocus): Probe crossover is BELOW sample plane
    
When the objective lens current increases:
    - Lens becomes stronger → focal length decreases
    - Crossover moves UP → overfocus increases → dF increases
    
Typical calibration slope:
    k = dF/dI ~= 1000-5000 nm per current unit (microscope dependent)
"""


def c1_to_defocus_nm(c1_angstrom: float) -> float:
    """
    Convert py4DSTEM C1 aberration to physical defocus in nm.
    
    dF [nm] = -C1 [Å] / 10
    """
    return -c1_angstrom / 10.0


def defocus_nm_to_c1(defocus_nm: float) -> float:
    """
    Convert physical defocus in nm to py4DSTEM C1 aberration.
    
    C1 [Å] = -dF [nm] * 10
    """
    return -defocus_nm * 10.0


# =============================================================================
# QUICK REFERENCE TABLE
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("ELECTRON WAVELENGTH TABLE")
    print("=" * 70)
    print(f"{'Energy (keV)':<15} {'λ (pm)':<12} {'λ (Å)':<12}")
    print("-" * 40)
    for E in [20, 60, 80, 100, 120, 200, 300]:
        lam_pm = electron_wavelength_pm(E)
        lam_A = electron_wavelength_A(E)
        print(f"{E:<15} {lam_pm:<12.4f} {lam_A:<12.5f}")
    
    print("\n" + "=" * 70)
    print("AU DIFFRACTION RING ANGLES AT 200 keV")
    print("=" * 70)
    for hkl, ring in CALIBRATION_RINGS["Au"].items():
        angle = get_ring_angle_mrad(ring.d_spacing_nm, 200)
        print(f"Au {hkl}: d = {ring.d_spacing_nm:.4f} nm → θ = {angle:.2f} mrad")
