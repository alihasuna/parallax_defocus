"""
Enhanced Parallax Defocus Pipeline

A production-ready py4DSTEM-based defocus estimation toolkit for Merlin 4D-STEM data.

Modules:
- physics_constants: Physical constants and crystallographic data
- enhanced_hp_loader: Load and process .hp files
- enhanced_parallax: Parallax defocus estimation engine
- diagnostics: Publication-quality diagnostic plots

Quick Start:
    >>> from enhanced import estimate_defocus_from_hp
    >>> result = estimate_defocus_from_hp("scan.hp", alpha_mrad=20)
    >>> print(f"Defocus: {result.defocus_nm:.1f} nm")

Author: Enhanced Parallax Pipeline
Date: 2026-02-08
"""

# Version
__version__ = "1.0.0"

__all__ = [
    # Version
    "__version__",
    # Physics
    "electron_wavelength_m",
    "electron_wavelength_pm",
    "electron_wavelength_A",
    "CALIBRATION_RINGS",
    "calibrate_qspace_from_ring",
    "c1_to_defocus_nm",
    "defocus_nm_to_c1",
    # Loader
    "EnhancedHPLoader",
    "HPDataset",
    "HPFormatError",
    # Parallax
    "EnhancedParallax",
    "ParallaxResult",
    "estimate_defocus_from_hp",
    # Diagnostics
    "plot_mean_cbed",
    "plot_shift_field",
    "plot_aberration_summary",
    "plot_defocus_vs_current",
    "generate_diagnostics",
]


def __getattr__(name):
    if name in {
        "electron_wavelength_m",
        "electron_wavelength_pm",
        "electron_wavelength_A",
        "CALIBRATION_RINGS",
        "calibrate_qspace_from_ring",
        "c1_to_defocus_nm",
        "defocus_nm_to_c1",
    }:
        from . import physics_constants as mod
        return getattr(mod, name)

    if name in {"EnhancedHPLoader", "HPDataset", "HPFormatError"}:
        from . import enhanced_hp_loader as mod
        return getattr(mod, name)

    if name in {"EnhancedParallax", "ParallaxResult", "estimate_defocus_from_hp"}:
        from . import enhanced_parallax as mod
        return getattr(mod, name)

    if name in {
        "plot_mean_cbed",
        "plot_shift_field",
        "plot_aberration_summary",
        "plot_defocus_vs_current",
        "generate_diagnostics",
    }:
        from . import diagnostics as mod
        return getattr(mod, name)

    raise AttributeError(f"module 'enhanced' has no attribute '{name}'")
