# Enhanced Parallax Defocus Pipeline

A production-ready py4DSTEM-based toolkit for estimating objective defocus (C₁) from Merlin 4D-STEM `.hp` datasets. Supports rectangular grid and hexagonal spiral scan patterns, ring-based Q-space calibration, higher-order aberration fitting, and publication-quality diagnostics.

---

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Project Structure](#project-structure)
3. [Quick Start](#quick-start)
4. [Step-by-Step Usage Guide](#step-by-step-usage-guide)
   - [Step 1: Single File Analysis](#step-1-single-file-analysis)
   - [Step 2: Batch Processing](#step-2-batch-processing)
   - [Step 3: Diagnostics Only](#step-3-diagnostics-only)
5. [Python API (Scripting)](#python-api-scripting)
6. [CLI Reference](#cli-reference)
7. [Configuration](#configuration)
8. [Understanding the Output](#understanding-the-output)
9. [Running Tests](#running-tests)
10. [Physics Notes](#physics-notes)
11. [Troubleshooting](#troubleshooting)

---

## Prerequisites

1. **Python ≥ 3.9** with the following packages installed:

   ```
   py4DSTEM
   numpy
   scipy
   pandas
   matplotlib
   h5py
   scikit-image
   tqdm
   ```

2. **Data files**: Hitachi `.hp` files (HDF5-based Merlin 4D-STEM data). Example data is in `../data/`.

3. **Activate your virtual environment** before running any commands:

   ```bash
   # Example — adjust for your environment
   source <path-to-your-venv>/bin/activate
   ```

---

## Project Structure

```
image_plane/enhanced/
├── run_defocus_pipeline.py    # CLI entry point (single / batch / diagnose)
├── enhanced_parallax.py       # Core parallax defocus estimation engine
├── enhanced_hp_loader.py      # .hp file loader with Q-space calibration
├── diagnostics.py             # Publication-quality diagnostic plots
├── physics_constants.py       # Physical constants, wavelength, d-spacings
├── config_template.yaml       # YAML config template (for reference)
├── test_physics_parity.py     # Unit tests (pytest)
├── __init__.py                # Package exports
└── README.md                  # This file
```

---

## Quick Start

Process a single `.hp` file and get defocus in one command:

```bash
cd image_plane/enhanced

python run_defocus_pipeline.py single \
    --hp_file /path/to/your_scan.hp \
    --alpha 20 \
    --diagnostics
```

This will:
- Load the `.hp` file
- Calibrate Q-space (BF-disk method by default)
- Run py4DSTEM Parallax to fit aberrations
- Print defocus result (dF in nm)
- Save `result.json` and `validation_report.json`
- Generate diagnostic plots

---

## Step-by-Step Usage Guide

### Step 1: Single File Analysis

Analyze one `.hp` file at a time.

**Basic usage** (minimal required arguments):

```bash
python run_defocus_pipeline.py single \
    --hp_file /path/to/your_scan.hp \
    --alpha 20
```

**With all options** (ring calibration, diagnostics, custom output):

```bash
python run_defocus_pipeline.py single \
    --hp_file /path/to/your_scan.hp \
    --alpha 20 \
    --energy 200 \
    --out ./my_results/ \
    --diagnostics \
    --calibrate_ring \
    --ring_material Au \
    --ring_hkl 111 \
    --max_order 4
```

**With background subtraction**:

```bash
python run_defocus_pipeline.py single \
    --hp_file /path/to/your_scan.hp \
    --alpha 20 \
    --background \
    --diagnostics
```

**With sign enforcement** (uses filename to infer expected sign):

```bash
python run_defocus_pipeline.py single \
    --hp_file /path/to/your_overfocus_scan.hp \
    --alpha 20 \
    --enforce_sign_prior \
    --diagnostics
```

**Output** (default: `<hp_file_parent>/defocus_analysis/`):
- `result.json` — aberration coefficients and metadata
- `validation_report.json` — quality gate results
- Diagnostic PNGs (if `--diagnostics` is used)

---

### Step 2: Batch Processing

Process all `.hp` files in a directory tree at once.

**Basic batch run**:

```bash
python run_defocus_pipeline.py batch \
    --data_root /path/to/data/ \
    --alpha 20 \
    --out ./results/
```

**With ring calibration and sign enforcement**:

```bash
python run_defocus_pipeline.py batch \
    --data_root /path/to/data/ \
    --alpha 20 \
    --out ./results/ \
    --calibrate_ring \
    --ring_material Au \
    --ring_hkl 111 \
    --enforce_sign_prior
```

**With custom objective lens currents** (for defocus-vs-current cross-check):

First create a `currents.json`:

```json
{
    "focus": 11.0440,
    "under": 11.0340,
    "over": 11.0540
}
```

Then run:

```bash
python run_defocus_pipeline.py batch \
    --data_root /path/to/data/ \
    --alpha 20 \
    --out ./results/ \
    --currents_json currents.json
```

**Output** (`./results/`):
- `defocus_results.csv` — table with defocus, C₁, rotation, Q calibration, current-slope cross-check for every file

The batch command automatically:
- Recursively finds all `.hp` files under `--data_root`
- Infers focus state (`focus` / `over` / `under`) from filename
- Groups results by tilt directory
- Computes defocus-vs-current slope per tilt group as an independent cross-check

---

### Step 3: Diagnostics Only

Generate full diagnostic plots without re-processing from scratch.

```bash
python run_defocus_pipeline.py diagnose \
    --hp_file /path/to/your_scan.hp \
    --alpha 20 \
    --out ./diagnostics_output/
```

**With ring calibration**:

```bash
python run_defocus_pipeline.py diagnose \
    --hp_file /path/to/your_hex_scan.hp \
    --alpha 20 \
    --calibrate_ring \
    --ring_material Au
```

**Output** (default: `<hp_file_parent>/diagnostics/`):

| Plot | Description |
|------|-------------|
| `diag_scan_coords_volts.png` | Raw voltage scan coordinates |
| `diag_scan_coords_nm.png` | Transformed nm coordinates |
| `diag_scan_surfaces.png` | 3D scan coordinate surfaces |
| `diag_dp_mean.png` | Log-scale mean diffraction pattern |
| `diag_dp_max.png` | Log-scale maximum diffraction pattern |
| `diag_bf_detector_overlay.png` | BF detector overlay on mean CBED |
| `diag_adf_detector_overlay.png` | ADF detector overlay |
| `diag_mean_cbed.png` | Mean CBED with BF disk detection |
| `diag_bright_field.png` | Virtual bright-field image |
| `diag_annular_dark_field.png` | Virtual ADF image |
| `diag_shift_field.png` | Parallax shift vector field |
| `diag_aberration_summary.png` | Aberration coefficients table |

---

## Python API (Scripting)

For integration into custom scripts or Jupyter notebooks:

### One-liner convenience function

```python
from enhanced import estimate_defocus_from_hp

result = estimate_defocus_from_hp(
    "/path/to/your_scan.hp",
    alpha_mrad=20
)

print(f"Defocus: {result.defocus_nm:.1f} nm")
print(f"C1: {result.C1_angstrom:.1f} Å")
print(f"Rotation: {result.rotation_deg:.1f}°")
```

### Full control (loader → engine → diagnostics)

```python
from enhanced.enhanced_hp_loader import EnhancedHPLoader
from enhanced.enhanced_parallax import EnhancedParallax
from enhanced.diagnostics import generate_diagnostics
from pathlib import Path

# 1. Load data
dataset = EnhancedHPLoader.load(
    "/path/to/your_scan.hp",
    alpha_mrad=20.0,
    subtract_background=False,
    verbose=True
)

# 2. Create engine and estimate defocus
engine = EnhancedParallax(
    dataset=dataset,
    energy_keV=200.0,
    alpha_mrad=20.0,
    use_rings=True,          # ring-based Q calibration
    ring_material="Au",
    ring_hkl="111",
    verbose=True
)

result = engine.estimate_defocus(
    device="cpu",             # or "gpu"
    max_aberration_order=4,
)

# 3. Generate diagnostics
if result.success:
    generate_diagnostics(
        dataset, result,
        output_dir=Path("./my_diagnostics"),
        prefix="analysis"
    )

# 4. Access all results
print(f"dF = {result.defocus_nm:.1f} nm")
print(f"C1 = {result.C1_angstrom:.1f} Å")
print(f"Q pixel size = {result.q_pixel_size_mrad:.4f} mrad/px")
print(f"Q source = {result.q_calibration_source}")
print(f"Astigmatism = {result.astigmatism}")
print(f"Spherical C3 = {result.spherical_C3:.0f} Å")
```

### Processing hex-spiral scans

Hexagonal scan patterns are automatically detected and interpolated to a rectangular grid:

```python
result = estimate_defocus_from_hp(
    "/path/to/your_hex_scan.hp",
    alpha_mrad=20
)
# Works the same way — hex interpolation is handled internally
```

---

## CLI Reference

### Global arguments (shared by all subcommands)

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--alpha` | float | *required* | Convergence semi-angle (mrad) |
| `--energy` | float | 200.0 | Beam energy (keV) |
| `--background` | flag | off | Enable Otsu-based background subtraction |
| `--calibrate_ring` | flag | off | Use diffraction ring for Q calibration |
| `--ring_material` | str | `Au` | Ring material (`Au`, `Si`, `Pt`, `Al`, `Cu`) |
| `--ring_hkl` | str | `111` | Miller index label (e.g. `111`, `220`) |
| `--physics_mode` | str | `enhanced_auto` | `enhanced_auto` or `supervisor_strict` |
| `--enforce_sign_prior` | flag | off | Flag sign conflicts (no auto-flip) |
| `--bg_center` | 2 floats | auto | Manual ADF center `CY CX` in pixels |
| `--bg_radii` | 2 floats | auto | Manual ADF annulus `R_INNER R_OUTER` in pixels |

### `single` subcommand

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--hp_file` | str | *required* | Path to `.hp` file |
| `--out` | str | auto | Output directory |
| `--gpu` | flag | off | Use GPU acceleration |
| `--max_order` | int | 4 | Max radial aberration order |
| `--diagnostics` | flag | off | Generate diagnostic plots |

### `batch` subcommand

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--data_root` | str | *required* | Root directory to search for `.hp` files |
| `--out` | str | *required* | Output directory |
| `--gpu` | flag | off | Use GPU acceleration |
| `--currents_json` | str | built-in | JSON with focus state → current mapping |

### `diagnose` subcommand

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--hp_file` | str | *required* | Path to `.hp` file |
| `--out` | str | auto | Output directory |

---

## Configuration

A YAML configuration template is provided at `config_template.yaml` for reference. Currently the pipeline is driven entirely by CLI arguments. The template documents all tunable parameters:

- Microscope settings (energy, convergence angle)
- Calibration method (BF-radius vs ring-based)
- Parallax alignment schedule
- Objective lens currents
- Output format preferences
- Processing device (CPU/GPU)

---

## Understanding the Output

### `result.json` (single mode)

```json
{
  "file": "your_scan.hp",
  "defocus_nm": -17.0,
  "C1_angstrom": 170.0,
  "rotation_deg": 45.2,
  "q_pixel_size_mrad": 0.3125,
  "q_calibration_source": "bf_radius",
  "astigmatism_A": [12.3, -5.6],
  "spherical_C3_A": 15000.0,
  "timestamp": "2026-02-09T10:30:00"
}
```

### `validation_report.json`

Contains quality gate pass/fail status, reconstruction convergence, FRC metrics, and calibration validity flags. Key fields:

- `quality_gates_passed`: `true` / `false`
- `quality_gate_failures`: list of specific failures
- `validation.recon_error_drop_fraction`: reconstruction improvement
- `validation.split_frc_lowq_mean`: Fourier ring correlation

### `defocus_results.csv` (batch mode)

| Column | Description |
|--------|-------------|
| `file` | `.hp` filename |
| `tilt_id` | Tilt group (from directory name) |
| `focus_state` | `focus` / `over` / `under` / `unknown` |
| `current` | Objective lens current |
| `defocus_nm` | Measured defocus (nm) |
| `C1_angstrom` | C₁ aberration (Å) |
| `rotation_deg` | Q→R rotation angle (°) |
| `q_pixel_size_mrad` | Q pixel size (mrad/px) |
| `q_calibration_source` | Calibration method used |
| `current_defocus_slope_nm_per_unit` | dF/dI slope per tilt group |
| `current_sign_check_pass` | Whether slope is positive (physics cross-check) |

---

## Running Tests

The test suite verifies physics parity with the supervisor's reference implementation.

```bash
cd image_plane/enhanced

# Run all tests
python -m pytest test_physics_parity.py -v

# Run a specific test
python -m pytest test_physics_parity.py::test_relativistic_wavelength_200kev -v
```

**Tests include:**
- Relativistic electron wavelength at 200 keV and 20 keV
- Coordinate transform (column swap + Y-inversion) matches supervisor convention
- Ring Q-calibration formula consistency
- Scattering angle calculation (full angle, not half-Bragg)
- Defocus sign convention: `dF = -C1/10`
- FRC curve correctness (identical → high, independent noise → low)
- Quality gate thresholds (reject low FRC, missing metrics, pass with good data)
- CLI import integrity
- Q-origin axis order regression test

---

## Physics Notes

### Sign Convention

This pipeline follows the **py4DSTEM / Kirkland convention**:

| Quantity | Relation |
|----------|----------|
| **C₁** (py4DSTEM) | Aberration coefficient in Å |
| **dF** (physical defocus) | `dF [nm] = -C₁ [Å] / 10` |
| **Overfocus** | `dF > 0` (lens stronger than in-focus) |
| **Underfocus** | `dF < 0` (lens weaker than in-focus) |

### Q-Space Calibration Methods

1. **BF-radius** (default): `Q_pixel = α_mrad / BF_radius_px`
2. **Ring-based** (`--calibrate_ring`): Uses known d-spacing (e.g., Au 111 at 0.2355 nm) to compute `Q_pixel = θ_ring / R_ring_px`

Ring-based calibration is more robust as it does not depend on knowing the convergence angle precisely.

### Coordinate Transform

The `.hp` voltage coordinates are transformed to physical nm coordinates following the supervisor's convention:
- `x_nm = nm_per_V × coords[:, 1]` (column swap)
- `y_nm = -nm_per_V × coords[:, 0]` (Y inversion)

---

## Troubleshooting

| Symptom | Likely Cause | Fix |
|---------|-------------|-----|
| `HPFormatError` | File is not a valid `.hp` HDF5 | Verify file with `h5dump` or `h5py` |
| Wrong sign on defocus | Q-calibration mismatch | Try `--calibrate_ring` for independent calibration |
| `CalibrationError` | nm_per_V not in metadata | Pass scanner calibration manually via API |
| Hex scan fails | Irregular scan pattern | Handled automatically; check data integrity |
| Import errors | Wrong working directory | `cd` into `enhanced/` or use package imports |
| No ring detected | Ring too faint or wrong material | Check mean CBED; try different `--ring_material` |
| Quality gate failures | See `validation_report.json` | Check specific gate failures listed in report |
| GPU errors | CUDA/cupy not installed | Remove `--gpu` flag to use CPU |

---

## Available `.hp` Data Files

Located in `../data/`:

**10×10 Grid Scans (rectangular)**:
| File | Focus State |
|------|-------------|
| `10by10grid_replica_C_focus.hp` | In-focus |
| `10by10grid_replica_C_overfocus_low.hp` | Slight overfocus |
| `10by10grid_replica_C_overfocus_medium.hp` | Medium overfocus |
| `10by10grid_replica_C_overfocus_high.hp` | Strong overfocus |
| `10by10grid_replica_C_underfocus_low.hp` | Slight underfocus |
| `10by10grid_replica_C_underfocus_medium.hp` | Medium underfocus |

**3-Ring Hex Spiral Scans**:
| File | Focus State |
|------|-------------|
| `3_ring_hex_focus_carbon_replica_C.hp` | In-focus |
| `3_ring_hex_overfocus_carbon_replica_C.hp` | Overfocus |
| `3_ring_hex_overfocus_high_carbon_replica_C.hp` | Strong overfocus |
| `3_ring_hex_underfocus_carbon_replica_C.hp` | Underfocus |
| `3_ring_hex_underfocus_low_carbon_replica_C.hp` | Slight underfocus |
