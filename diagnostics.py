"""
diagnostics.py

Publication-quality diagnostic plots for parallax defocus estimation.
Provides visualization of mean CBED, BF disk detection, parallax shifts,
and aberration fitting results.

Author: Enhanced Parallax Pipeline
Date: 2026-02-08
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.colors import LogNorm
from matplotlib import cm
from pathlib import Path
from typing import Optional, Tuple, Dict
import warnings

try:
    import py4DSTEM
except ImportError:
    py4DSTEM = None

# Local imports - support both package and direct execution
try:
    from .enhanced_hp_loader import HPDataset
    from .enhanced_parallax import ParallaxResult
except ImportError:
    from enhanced_hp_loader import HPDataset
    from enhanced_parallax import ParallaxResult


# =============================================================================
# STYLE CONFIGURATION
# =============================================================================

# Publication-quality defaults
PLOT_STYLE = {
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.grid': True,
    'grid.alpha': 0.3,
}


def apply_style():
    """Apply publication-quality matplotlib style."""
    plt.rcParams.update(PLOT_STYLE)


def _robust_linear_limits(arr: np.ndarray, low: float = 1.0, high: float = 99.5) -> Tuple[float, float]:
    """Return robust vmin/vmax for linear display."""
    a = np.asarray(arr, dtype=float)
    finite = a[np.isfinite(a)]
    if finite.size == 0:
        return 0.0, 1.0
    vmin = float(np.percentile(finite, low))
    vmax = float(np.percentile(finite, high))
    if vmax <= vmin:
        vmax = vmin + 1e-6
    return vmin, vmax


def _robust_log_limits(arr: np.ndarray, low: float = 0.5, high: float = 99.8) -> Tuple[float, float]:
    """Return robust vmin/vmax for log display."""
    a = np.asarray(arr, dtype=float)
    positive = a[(np.isfinite(a)) & (a > 0)]
    if positive.size == 0:
        return 1e-6, 1.0
    vmin = float(np.percentile(positive, low))
    vmax = float(np.percentile(positive, high))
    vmin = max(vmin, 1e-6)
    if vmax <= vmin:
        vmax = vmin * 10.0
    return vmin, vmax


def _finalize_image_axes(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
    """Consistent cleanup for image-like axes."""
    ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(False)


def _upsample_for_display(arr: np.ndarray, min_size: int = 256) -> np.ndarray:
    """Upsample low-resolution images for cleaner display only."""
    a = np.asarray(arr)
    if a.ndim != 2:
        return a
    h, w = a.shape
    scale = max(1, int(np.ceil(min_size / max(1, min(h, w)))))
    if scale <= 1:
        return a
    try:
        from scipy.ndimage import zoom
        return zoom(a, zoom=scale, order=3)
    except Exception:
        return np.kron(a, np.ones((scale, scale), dtype=a.dtype))


# =============================================================================
# MEAN CBED DIAGNOSTIC
# =============================================================================

def plot_mean_cbed(
    dataset: HPDataset,
    output_path: Optional[Path] = None,
    show: bool = True,
    figsize: Tuple[int, int] = (12, 5)
) -> plt.Figure:
    """
    Plot mean CBED pattern with BF disk overlay.
    
    Args:
        dataset: Loaded HPDataset with data and calibrations
        output_path: Save figure to this path (optional)
        show: Display figure interactively
        figsize: Figure size in inches
        
    Returns:
        matplotlib Figure object
    """
    apply_style()
    
    # Compute mean CBED
    mean_cbed = np.mean(dataset.data, axis=(0, 1))
    
    # Get BF parameters
    if dataset.bf_center_px is not None:
        cy, cx = dataset.bf_center_px
    else:
        cy, cx = np.array(mean_cbed.shape) / 2
    
    if dataset.bf_radius_px is not None:
        radius = dataset.bf_radius_px
    else:
        radius = min(mean_cbed.shape) * 0.1
    
    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Linear scale
    lin_vmin, lin_vmax = _robust_linear_limits(mean_cbed)
    im0 = axes[0].imshow(mean_cbed, cmap='gray', origin='lower', vmin=lin_vmin, vmax=lin_vmax)
    circle0 = Circle((cx, cy), radius, fill=False, color='red', linewidth=2)
    axes[0].add_patch(circle0)
    axes[0].plot(cx, cy, 'r+', markersize=15, markeredgewidth=2)
    _finalize_image_axes(axes[0], 'Mean CBED (linear)', 'Qx (pixels)', 'Qy (pixels)')
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04, label='Intensity')
    
    # Log scale - handle edge cases for normalized/low-dynamic-range data
    vmin_log, vmax_log = _robust_log_limits(mean_cbed)
    im1 = axes[1].imshow(mean_cbed, cmap='viridis', origin='lower', 
                          norm=LogNorm(vmin=vmin_log, vmax=vmax_log))
    circle1 = Circle((cx, cy), radius, fill=False, color='white', linewidth=2)
    axes[1].add_patch(circle1)
    axes[1].plot(cx, cy, 'w+', markersize=15, markeredgewidth=2)
    _finalize_image_axes(axes[1], 'Mean CBED (log scale)', 'Qx (pixels)', 'Qy (pixels)')
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label='log₁₀(Intensity)')
    
    # Annotation
    q_cal = dataset.Q_pixel_size_mrad or 0
    info_text = (
        f"BF center: ({cx:.1f}, {cy:.1f}) px\n"
        f"BF radius: {radius:.1f} px\n"
        f"Q calibration: {q_cal:.4f} mrad/px"
    )
    fig.text(0.5, 0.02, info_text, ha='center', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    
    if output_path is not None:
        plt.savefig(output_path)
        print(f"  Saved: {output_path}")
    
    if show:
        plt.show()
    
    return fig


# =============================================================================
# PARALLAX SHIFT FIELD
# =============================================================================

def plot_shift_field(
    result: ParallaxResult,
    output_path: Optional[Path] = None,
    show: bool = True,
    arrow_freq: int = 4,
    figsize: Tuple[int, int] = (8, 8)
) -> Optional[plt.Figure]:
    """
    Plot parallax shift vector field.
    
    Args:
        result: ParallaxResult from defocus estimation
        output_path: Save figure to this path
        show: Display figure
        arrow_freq: Frequency for arrow subsampling
        figsize: Figure size
        
    Returns:
        Figure or None if no parallax object
    """
    apply_style()
    
    if result.parallax_object is None:
        warnings.warn("No parallax object in result, cannot plot shifts")
        return None
    
    parallax = result.parallax_object
    
    # Try to call built-in method
    if hasattr(parallax, 'show_shifts'):
        fig, ax = plt.subplots(figsize=figsize)
        parallax.show_shifts(plot_arrow_freq=arrow_freq)
        
        if output_path is not None:
            plt.savefig(output_path)
            print(f"  Saved: {output_path}")
        
        if show:
            plt.show()
        
        return plt.gcf()
    
    return None


# =============================================================================
# ABERRATION SUMMARY
# =============================================================================

def plot_aberration_summary(
    result: ParallaxResult,
    output_path: Optional[Path] = None,
    show: bool = True,
    figsize: Tuple[int, int] = (10, 6)
) -> plt.Figure:
    """
    Create aberration summary figure with coefficients table.
    
    Args:
        result: ParallaxResult from defocus estimation
        output_path: Save figure to this path
        show: Display figure
        figsize: Figure size
        
    Returns:
        matplotlib Figure
    """
    apply_style()
    
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis('off')
    
    # Build table data
    rows = []
    
    # C1 (defocus)
    rows.append(['C1 (defocus)', f'{result.C1_angstrom:.1f}', 'Å', f'{result.defocus_nm:.1f} nm'])
    
    # Astigmatism
    if not np.isnan(result.astigmatism[0]):
        rows.append(['A1x (astig)', f'{result.astigmatism[0]:.0f}', 'Å', ''])
        rows.append(['A1y (astig)', f'{result.astigmatism[1]:.0f}', 'Å', ''])
    
    # C3 (spherical)
    if not np.isnan(result.spherical_C3):
        c3_mm = result.spherical_C3 / 1e7
        rows.append(['C3 (spherical)', f'{result.spherical_C3:.0f}', 'Å', f'{c3_mm:.2f} mm'])
    
    # Coma
    if not np.isnan(result.coma[0]):
        rows.append(['Coma x', f'{result.coma[0]:.0f}', 'Å', ''])
        rows.append(['Coma y', f'{result.coma[1]:.0f}', 'Å', ''])
    
    # Rotation
    if not np.isnan(result.rotation_deg):
        rows.append(['Rotation Q→R', f'{result.rotation_deg:.2f}', '°', ''])
    
    # Create table
    columns = ['Aberration', 'Value', 'Unit', 'Physical']
    table = ax.table(
        cellText=rows,
        colLabels=columns,
        loc='center',
        cellLoc='center',
        colColours=['lightblue'] * 4,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.2, 1.8)
    
    ax.set_title('Aberration Coefficients Summary', fontsize=14, fontweight='bold', pad=20)
    
    # Status indicator
    status_color = 'green' if result.success else 'red'
    status_text = 'SUCCESS' if result.success else f'FAILED: {result.error_message}'
    fig.text(0.5, 0.02, status_text, ha='center', fontsize=12, color=status_color,
             fontweight='bold')
    
    plt.tight_layout()
    
    if output_path is not None:
        plt.savefig(output_path)
        print(f"  Saved: {output_path}")
    
    if show:
        plt.show()
    
    return fig


# =============================================================================
# DEFOCUS VS CURRENT CALIBRATION
# =============================================================================

def plot_defocus_vs_current(
    currents: np.ndarray,
    defocus_values: np.ndarray,
    defocus_errors: Optional[np.ndarray] = None,
    tilt_id: str = "",
    output_path: Optional[Path] = None,
    show: bool = True,
    figsize: Tuple[int, int] = (8, 6)
) -> plt.Figure:
    """
    Plot defocus vs lens current with linear fit.
    
    Args:
        currents: Objective lens current values
        defocus_values: Measured defocus values (nm)
        defocus_errors: Error bars (optional)
        tilt_id: Tilt identifier for title
        output_path: Save path
        show: Display figure
        figsize: Figure size
        
    Returns:
        matplotlib Figure
    """
    apply_style()
    
    from scipy.stats import linregress
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot data points
    if defocus_errors is not None:
        ax.errorbar(currents, defocus_values, yerr=defocus_errors,
                    fmt='o', markersize=10, capsize=5, label='Measured')
    else:
        ax.scatter(currents, defocus_values, s=100, zorder=5, label='Measured')
    
    # Linear fit
    mask = np.isfinite(currents) & np.isfinite(defocus_values)
    if mask.sum() >= 2:
        slope, intercept, r_value, _, std_err = linregress(
            currents[mask], defocus_values[mask]
        )
        
        x_fit = np.linspace(currents[mask].min(), currents[mask].max(), 100)
        y_fit = slope * x_fit + intercept
        
        ax.plot(x_fit, y_fit, 'r--', linewidth=2,
                label=f'Fit: k = {slope:.1f} nm/unit (R² = {r_value**2:.4f})')
        
        # Annotation
        ax.text(0.05, 0.95, f'Slope: {slope:.1f} nm/unit\nIntercept: {intercept:.1f} nm',
                transform=ax.transAxes, fontsize=11, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    ax.set_xlabel('Objective Current (instrument units)', fontsize=12)
    ax.set_ylabel('Defocus (nm)', fontsize=12)
    ax.set_title(f'Defocus Calibration{": " + tilt_id if tilt_id else ""}',
                 fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path is not None:
        plt.savefig(output_path)
        print(f"  Saved: {output_path}")
    
    if show:
        plt.show()
    
    return fig


def plot_scan_trajectory(dataset: HPDataset, output_dir: Path, prefix: str = "diag") -> None:
    """Plot raw voltage and transformed nm scan trajectories."""
    coord_data = dataset.metadata.get('coord_data_volts') if dataset.metadata else None
    if coord_data is None:
        return

    fig, ax = plt.subplots(figsize=(7, 6))
    cidx = np.arange(coord_data.shape[0])
    ax.plot(coord_data[:, 0], coord_data[:, 1], linestyle='-', color='0.75', linewidth=0.8)
    sc = ax.scatter(coord_data[:, 0], coord_data[:, 1], c=cidx, s=16, cmap='plasma', zorder=3)
    n_preview = min(10, coord_data.shape[0])
    ax.plot(coord_data[:n_preview, 0], coord_data[:n_preview, 1], marker='x', linestyle='-', color='red')
    ax.set_xlabel('coord col 0 (V)')
    ax.set_ylabel('coord col 1 (V)')
    ax.set_title('Scan trajectory in voltage space')
    ax.set_aspect('equal', adjustable='box')
    plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label='Scan index')
    plt.tight_layout()
    plt.savefig(output_dir / f"{prefix}_scan_coords_volts.png")
    plt.close(fig)

    if dataset.scan_coords_nm is None:
        return

    x = dataset.scan_coords_nm['x'].ravel()
    y = dataset.scan_coords_nm['y'].ravel()
    fig, ax = plt.subplots(figsize=(7, 6))
    cidx = np.arange(x.size)
    ax.plot(x, y, linestyle='-', color='0.75', linewidth=0.8)
    sc = ax.scatter(x, y, c=cidx, s=16, cmap='plasma', zorder=3)
    n_preview = min(10, x.size)
    ax.plot(x[:n_preview], y[:n_preview], marker='x', linestyle='-', color='red')
    ax.set_xlabel('x (nm)')
    ax.set_ylabel('y (nm)')
    ax.set_title('Scan trajectory in real-space')
    ax.set_aspect('equal', adjustable='box')
    plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label='Scan index')
    plt.tight_layout()
    plt.savefig(output_dir / f"{prefix}_scan_coords_nm.png")
    plt.close(fig)


def plot_scan_coordinate_surfaces(dataset: HPDataset, output_dir: Path, prefix: str = "diag") -> None:
    """3D surfaces of x and y scan coordinates."""
    if dataset.scan_coords_nm is None:
        return

    x = dataset.scan_coords_nm['x']
    y = dataset.scan_coords_nm['y']
    ny, nx = x.shape
    row_n = np.arange(ny)
    col_n = np.arange(nx)
    X, Y = np.meshgrid(col_n, row_n)

    fig = plt.figure(figsize=(12, 5))
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    s1 = ax1.plot_surface(X, Y, x, rstride=1, cstride=1, cmap=cm.get_cmap('coolwarm'), linewidth=0, antialiased=True)
    ax1.set_xlabel('Col')
    ax1.set_ylabel('Row')
    ax1.set_title('X coordinate surface')
    ax1.view_init(elev=25, azim=-125)
    fig.colorbar(s1, ax=ax1, fraction=0.046, pad=0.04)

    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    s2 = ax2.plot_surface(X, Y, y, rstride=1, cstride=1, cmap=cm.get_cmap('coolwarm'), linewidth=0, antialiased=True)
    ax2.set_xlabel('Col')
    ax2.set_ylabel('Row')
    ax2.set_title('Y coordinate surface')
    ax2.view_init(elev=25, azim=-125)
    fig.colorbar(s2, ax=ax2, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(output_dir / f"{prefix}_scan_surfaces.png")
    plt.close(fig)


def plot_dp_statistics(dataset: HPDataset, output_dir: Path, prefix: str = "diag") -> None:
    """Plot mean and max diffraction patterns on log scale."""
    dp_mean = np.mean(dataset.data, axis=(0, 1))
    dp_max = np.max(dataset.data, axis=(0, 1))

    for name, dp in (("dp_mean", dp_mean), ("dp_max", dp_max)):
        vmin, vmax = _robust_log_limits(dp)
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(dp, cmap='magma', origin='lower', norm=LogNorm(vmin=vmin, vmax=vmax), interpolation='bicubic', resample=True)
        _finalize_image_axes(ax, f'{name} (log)', 'Qx (px)', 'Qy (px)')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        plt.savefig(output_dir / f"{prefix}_{name}.png")
        plt.close(fig)


def plot_virtual_bf_adf_and_background(dataset: HPDataset, output_dir: Path, prefix: str = "diag") -> Dict:
    """Generate BF/ADF virtual images, detector overlays, and background masks."""
    data = dataset.data
    ny, nx, qy, qx = data.shape
    mean_dp = data.mean(axis=(0, 1))

    if dataset.bf_center_px is not None:
        cy, cx = dataset.bf_center_px
    else:
        cy, cx = np.array([qy, qx]) / 2

    if dataset.bf_radius_px is not None:
        bf_radius = float(dataset.bf_radius_px)
    else:
        bf_radius = min(qy, qx) * 0.1

    y_idx, x_idx = np.indices((qy, qx))
    rr = np.sqrt((y_idx - cy) ** 2 + (x_idx - cx) ** 2)
    bf_mask_q = rr <= bf_radius
    r_inner = max(bf_radius * 1.8, min(qy, qx) * 0.2)
    r_outer = min(min(qy, qx) * 0.48, bf_radius * 6.0)
    adf_mask_q = (rr >= r_inner) & (rr <= r_outer)

    bf_image = np.sum(data[:, :, bf_mask_q], axis=-1)
    adf_image = np.sum(data[:, :, adf_mask_q], axis=-1)

    fig, ax = plt.subplots(figsize=(7, 6))
    vmin, vmax = _robust_log_limits(mean_dp)
    im = ax.imshow(mean_dp, cmap='gray', origin='lower', norm=LogNorm(vmin=vmin, vmax=vmax), interpolation='bicubic', resample=True)
    ax.add_patch(Circle((cx, cy), bf_radius, fill=False, color='lime', linewidth=2))
    _finalize_image_axes(ax, 'BF detector on mean DP', 'Qx (px)', 'Qy (px)')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(output_dir / f"{prefix}_bf_detector_overlay.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    vmin, vmax = _robust_log_limits(mean_dp)
    im = ax.imshow(mean_dp, cmap='gray', origin='lower', norm=LogNorm(vmin=vmin, vmax=vmax), interpolation='bicubic', resample=True)
    ax.add_patch(Circle((cx, cy), r_inner, fill=False, color='cyan', linewidth=1.5))
    ax.add_patch(Circle((cx, cy), r_outer, fill=False, color='cyan', linewidth=1.5))
    _finalize_image_axes(ax, 'ADF annulus on mean DP', 'Qx (px)', 'Qy (px)')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(output_dir / f"{prefix}_adf_detector_overlay.png")
    plt.close(fig)

    bf_show = _upsample_for_display(bf_image)
    fig, ax = plt.subplots(figsize=(7, 6))
    vmin, vmax = _robust_linear_limits(bf_image, 1.0, 99.2)
    im = ax.imshow(
        bf_show,
        cmap='gray',
        origin='lower',
        vmin=vmin,
        vmax=vmax,
        interpolation='bicubic',
        resample=True,
    )
    _finalize_image_axes(ax, 'Virtual bright-field image', 'scan x (upsampled)', 'scan y (upsampled)')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(output_dir / f"{prefix}_bright_field.png")
    plt.close(fig)

    adf_show = _upsample_for_display(adf_image)
    fig, ax = plt.subplots(figsize=(7, 6))
    vmin, vmax = _robust_linear_limits(adf_image, 1.0, 99.2)
    im = ax.imshow(
        adf_show,
        cmap='inferno',
        origin='lower',
        vmin=vmin,
        vmax=vmax,
        interpolation='bicubic',
        resample=True,
    )
    _finalize_image_axes(ax, 'Virtual annular dark-field image', 'scan x (upsampled)', 'scan y (upsampled)')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(output_dir / f"{prefix}_annular_dark_field.png")
    plt.close(fig)

    try:
        from skimage.filters import threshold_otsu
        thr = threshold_otsu(adf_image)
    except Exception:
        thr = np.percentile(adf_image, 50)

    bg_mask_r = adf_image < thr

    particle_mask = (~bg_mask_r).astype(float)
    mask_show = _upsample_for_display(particle_mask)
    fig, ax = plt.subplots(figsize=(7, 6))
    vmin, vmax = _robust_linear_limits(adf_image, 1.0, 99.2)
    base = ax.imshow(
        adf_show,
        cmap='inferno',
        origin='lower',
        vmin=vmin,
        vmax=vmax,
        interpolation='bicubic',
        resample=True,
    )
    overlay = np.ma.masked_where(mask_show < 0.5, mask_show)
    ax.imshow(overlay, cmap='spring', alpha=0.25, origin='lower', interpolation='nearest')
    _finalize_image_axes(ax, 'Particle mask overlay on ADF', 'scan x (upsampled)', 'scan y (upsampled)')
    plt.colorbar(base, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(output_dir / f"{prefix}_adf_background_mask.png")
    plt.close(fig)

    support = data[bg_mask_r, :, :]
    particle = data[~bg_mask_r, :, :]
    support_diff = support.mean(axis=0) if support.size else data.mean(axis=(0, 1))
    particle_diff = particle.mean(axis=0) if particle.size else data.mean(axis=(0, 1))

    for name, arr in (("support_diff_mean", support_diff), ("particle_diff_mean", particle_diff)):
        vmin, vmax = _robust_log_limits(arr)
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(arr, cmap='magma', origin='lower', norm=LogNorm(vmin=vmin, vmax=vmax), interpolation='bicubic', resample=True)
        _finalize_image_axes(ax, f'{name} (log)', 'Qx (px)', 'Qy (px)')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        plt.savefig(output_dir / f"{prefix}_{name}.png")
        plt.close(fig)

    bg_pattern = support_diff.copy()
    bg_pattern[bg_pattern == 0] = 1.0
    data_norm = np.abs(data / bg_pattern)

    return {
        'bf_image': bf_image,
        'adf_image': adf_image,
        'bg_mask_r': bg_mask_r,
        'support_diff': support_diff,
        'particle_diff': particle_diff,
        'data_norm': data_norm,
    }


def plot_bragg_outputs(dataset: HPDataset, aux: Dict, output_dir: Path, prefix: str = "diag") -> None:
    """Approximate supervisor-style Bragg outputs using py4DSTEM when available."""
    if py4DSTEM is None:
        return

    try:
        data_norm = aux['data_norm']
        adf = aux['adf_image']
        bg_mask = aux['bg_mask_r']

        dc_raw = py4DSTEM.DataCube(dataset.data)
        dc_norm = py4DSTEM.DataCube(data_norm)

        probe = dc_norm.get_vacuum_probe(ROI=bg_mask)
        alpha_pr, _, _ = py4DSTEM.process.calibration.get_probe_size(probe.probe)
        probe.get_kernel(mode='sigmoid', radii=(alpha_pr, 3 * alpha_pr))

        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(probe.kernel, cmap='viridis', origin='lower', interpolation='bicubic', resample=True)
        _finalize_image_axes(ax, 'Probe kernel', 'Qx (px)', 'Qy (px)')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        plt.savefig(output_dir / f"{prefix}_probe_kernel.png")
        plt.close(fig)

        flat_idx = np.argsort(adf.ravel())
        top_idx = flat_idx[-6:]
        rxs, rys = np.unravel_index(top_idx, adf.shape)

        fig, ax = plt.subplots(figsize=(7, 6))
        vmin, vmax = _robust_linear_limits(adf, 1.0, 99.2)
        im = ax.imshow(adf, cmap='gray', origin='lower', vmin=vmin, vmax=vmax, interpolation='bicubic', resample=True)
        ax.scatter(rys, rxs, c='r', s=40)
        _finalize_image_axes(ax, 'Sample positions for disk tuning', 'scan x (px)', 'scan y (px)')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        plt.savefig(output_dir / f"{prefix}_selected_positions.png")
        plt.close(fig)

        detect_params = {
            'minAbsoluteIntensity': 10,
            'minRelativeIntensity': 0.2,
            'minPeakSpacing': 10,
            'edgeBoundary': 5,
            'sigma_dp': 1,
            'sigma': 1,
            'maxNumPeaks': 10,
            'subpixel': 'poly',
            'corrPower': 1.5,
        }

        bragg_raw = dc_raw.find_Bragg_disks(template=probe.kernel, **detect_params)
        bragg_norm = dc_norm.find_Bragg_disks(template=probe.kernel, **detect_params)

        bvm_raw = bragg_raw.histogram(mode='raw')
        bvm_norm = bragg_norm.histogram(mode='raw', sampling=1)

        for name, bvm in (("bvm_raw", bvm_raw), ("bvm_bg_norm", bvm_norm)):
            fig, ax = plt.subplots(figsize=(7, 6))
            arr = np.array(bvm.data if hasattr(bvm, 'data') else bvm)
            lin_vmin, lin_vmax = _robust_linear_limits(arr, 1.0, 99.8)
            im = ax.imshow(arr, cmap='magma', origin='lower', vmin=lin_vmin, vmax=lin_vmax, interpolation='bicubic', resample=True)
            _finalize_image_axes(ax, name, 'Qx (px)', 'Qy (px)')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            plt.tight_layout()
            plt.savefig(output_dir / f"{prefix}_{name}.png")
            plt.close(fig)

        x_arr = np.array([])
        y_arr = np.array([])
        intens = np.array([])
        for ii in range(bragg_norm.shape[0]):
            for jj in range(bragg_norm.shape[1]):
                x_arr = np.hstack((x_arr, bragg_norm.cal[ii, jj].data['qx']))
                y_arr = np.hstack((y_arr, bragg_norm.cal[ii, jj].data['qy']))
                intens = np.hstack((intens, bragg_norm.cal[ii, jj].data['intensity']))

        if x_arr.size:
            rr = np.sqrt(x_arr ** 2 + y_arr ** 2)
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.hist(rr, weights=intens, bins=200, edgecolor='black')
            ax.set_xlabel('Radial q (px)')
            ax.set_ylabel('Weighted intensity')
            ax.set_title('Bragg radial histogram (weighted)')
            plt.tight_layout()
            plt.savefig(output_dir / f"{prefix}_bragg_radial_hist.png")
            plt.close(fig)

        try:
            pos = np.array([
                [0.0, 0.0, 0.0],
                [0.0, 0.5, 0.5],
                [0.5, 0.0, 0.5],
                [0.5, 0.5, 0.0],
            ])
            crystal = py4DSTEM.process.diffraction.Crystal(pos, [79, 79, 79, 79], 4.08)
            crystal.calculate_structure_factors(1.5)
            crystal.plot_scattering_intensity()
            plt.tight_layout()
            plt.savefig(output_dir / f"{prefix}_au_structure_factors.png")
            plt.close(plt.gcf())
        except Exception:
            pass
    except Exception as exc:
        warnings.warn(f"Bragg diagnostic generation skipped: {exc}")


# =============================================================================
# FULL DIAGNOSTIC SUITE
# =============================================================================

def generate_diagnostics(
    dataset: HPDataset,
    result: ParallaxResult,
    output_dir: Path,
    prefix: str = "diag",
    include_supervisor_outputs: bool = True,
) -> None:
    """
    Generate full diagnostic suite and save to directory.
    
    Args:
        dataset: Loaded HPDataset
        result: ParallaxResult from defocus estimation
        output_dir: Directory to save plots
        prefix: Filename prefix
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n  Generating diagnostics in {output_dir}/")
    
    # Mean CBED
    plot_mean_cbed(
        dataset,
        output_path=output_dir / f"{prefix}_mean_cbed.png",
        show=False
    )

    if include_supervisor_outputs:
        plot_scan_trajectory(dataset, output_dir, prefix)
        plot_scan_coordinate_surfaces(dataset, output_dir, prefix)
        plot_dp_statistics(dataset, output_dir, prefix)
        aux = plot_virtual_bf_adf_and_background(dataset, output_dir, prefix)
        plot_bragg_outputs(dataset, aux, output_dir, prefix)
    
    # Shift field
    if result.parallax_object is not None:
        plot_shift_field(
            result,
            output_path=output_dir / f"{prefix}_shifts.png",
            show=False
        )
    
    # Aberration summary
    plot_aberration_summary(
        result,
        output_path=output_dir / f"{prefix}_aberrations.png",
        show=False
    )
    
    print(f"  ✓ Diagnostics complete")


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    print("Diagnostics module - import and use functions directly")
