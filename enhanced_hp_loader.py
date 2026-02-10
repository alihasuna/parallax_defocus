"""
enhanced_hp_loader.py

Production-ready HDF5 loader for Hitachi .hp 4D-STEM data (Merlin detector).
Combines supervisor's real-world patterns with enhanced error handling,
background subtraction, and dual Q-space calibration.

Features:
- Full compatibility with supervisor's coordinate transforms
- Otsu-based background subtraction for nanoparticle samples
- Ring-based AND BF-radius Q-calibration methods
- Memory-efficient loading for large datasets
- Comprehensive metadata extraction

Author: Enhanced Parallax Pipeline
Date: 2026-02-08
"""

import h5py
import numpy as np
import json
from pathlib import Path
from typing import Tuple, Dict, Optional, Union
from dataclasses import dataclass, field
import warnings

# Local imports - support both package and direct execution
try:
    from .physics_constants import (
        electron_wavelength_m,
        CALIBRATION_RINGS,
        get_ring_angle_mrad,
        calibrate_qspace_from_ring,
    )
except ImportError:
    from physics_constants import (
        electron_wavelength_m,
        CALIBRATION_RINGS,
        get_ring_angle_mrad,
        calibrate_qspace_from_ring,
    )


# =============================================================================
# EXCEPTIONS
# =============================================================================

class HPFormatError(Exception):
    """Raised when .hp file format is not recognized or incompatible."""
    pass


class CalibrationError(Exception):
    """Raised when calibration cannot be determined."""
    pass


# =============================================================================
# DATA CONTAINER
# =============================================================================

@dataclass
class HPDataset:
    """
    Container for loaded .hp 4D-STEM dataset with metadata.
    
    Attributes:
        data: 4D diffraction data (Ny, Nx, Qy, Qx)
        grid_shape: Scan grid dimensions (Ny, Nx)
        scan_coords_nm: Physical scan coordinates in nm
        R_pixel_size_nm: Real-space pixel size in nm
        Q_pixel_size_mrad: Reciprocal-space pixel size in mrad/pixel (if calibrated)
        metadata: Full metadata dictionary
        filepath: Source file path
    """
    data: np.ndarray
    grid_shape: np.ndarray
    scan_coords_nm: Optional[Dict[str, np.ndarray]] = None
    R_pixel_size_nm: Optional[float] = None
    Q_pixel_size_mrad: Optional[float] = None
    bf_center_px: Optional[Tuple[float, float]] = None
    bf_radius_px: Optional[float] = None
    metadata: Dict = field(default_factory=dict)
    filepath: str = ""
    
    # Optional background-subtracted data
    data_bg_subtracted: Optional[np.ndarray] = None
    background_pattern: Optional[np.ndarray] = None
    background_mask_r: Optional[np.ndarray] = None


# =============================================================================
# MAIN LOADER CLASS
# =============================================================================

class EnhancedHPLoader:
    """
    Enhanced loader for Hitachi .hp files (HDF5-based Merlin 4D-STEM data).
    
    REAL .hp FORMAT (from supervisor's working code):
        - /diffraction/micrograph: 4D data as (N_total, Qy, Qx) - FLATTENED scan
        - /coords: Scan positions in VOLTAGE units (N_total, 2)
        - /attrs: JSON metadata with scanCalibration, meshParams, etc.
        
    Usage:
        >>> dataset = EnhancedHPLoader.load("scan.hp")
        >>> print(dataset.data.shape)
        (128, 128, 256, 256)
        
        >>> # With background subtraction
        >>> dataset = EnhancedHPLoader.load("scan.hp", subtract_background=True)
    """
    
    @staticmethod
    def load(
        filepath: Union[str, Path],
        nm_per_V: Optional[float] = None,
        use_metadata_calib: bool = True,
        subtract_background: bool = False,
        background_percentile: float = 50.0,
        background_center_px: Optional[Tuple[float, float]] = None,
        background_radii_px: Optional[Tuple[float, float]] = None,
        alpha_mrad: Optional[float] = None,
        verbose: bool = True
    ) -> HPDataset:
        """
        Load .hp file with complete processing.
        
        Args:
            filepath: Path to .hp file
            nm_per_V: Manual scan calibration (nm per volt). If None, read from metadata.
            use_metadata_calib: Use scanCalibration from metadata if available
            subtract_background: Apply Otsu-based background subtraction
            background_percentile: Percentile for background region selection
            background_center_px: Optional detector center (cy, cx) for ADF mask
            background_radii_px: Optional (r_inner, r_outer) for ADF mask in pixels
            alpha_mrad: Convergence semi-angle (for Q-calibration from BF disk)
            verbose: Print diagnostic info
            
        Returns:
            HPDataset containing data, metadata, and calibrations
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"File not found: {filepath}")
        
        if verbose:
            print(f"\n{'='*70}")
            print(f"Loading HP file: {filepath.name}")
            print(f"{'='*70}")
        
        # Initialize result
        result = HPDataset(
            data=np.array([]),
            grid_shape=np.array([0, 0]),
            filepath=str(filepath)
        )
        
        with h5py.File(filepath, 'r') as f:
            # ========== Load diffraction data ==========
            dp_data = EnhancedHPLoader._load_diffraction_data(f, verbose)
            
            # ========== Load coordinates ==========
            coord_data, has_coords = EnhancedHPLoader._load_coordinates(f, verbose)
            
            # ========== Parse metadata ==========
            metadata, grid_shape, nm_per_V = EnhancedHPLoader._parse_metadata(
                f, nm_per_V, use_metadata_calib, verbose
            )
            result.metadata = metadata

            if has_coords and coord_data is not None:
                result.metadata['coord_data_volts'] = coord_data

            if 'overview/micrograph' in f:
                result.metadata['overview_micrograph'] = np.array(f['overview/micrograph'])
            
            # ========== Infer grid shape if needed ==========
            if grid_shape is None:
                grid_shape = EnhancedHPLoader._infer_grid_shape(
                    dp_data, coord_data, has_coords, verbose
                )
            result.grid_shape = grid_shape
            
            # ========== Transform coordinates ==========
            if has_coords and coord_data is not None and nm_per_V is not None:
                scan_coords_nm = EnhancedHPLoader._transform_coordinates(
                    coord_data, nm_per_V, grid_shape, verbose
                )
                result.scan_coords_nm = scan_coords_nm
                
                # Compute R-space pixel size
                R_pixel_size = EnhancedHPLoader._estimate_step_nm(scan_coords_nm)
                result.R_pixel_size_nm = R_pixel_size
                
                if verbose and np.isfinite(R_pixel_size):
                    print(f"\n✓ R-space calibration: {R_pixel_size:.4f} nm/pixel")
            
            # ========== Reshape to 4D (handle HexSpiral) ==========
            is_hex_spiral = False
            if metadata.get('raw_attrs'):
                style = metadata['raw_attrs'].get('style', {})
                if isinstance(style, dict) and 'HexSpiral' in style.get('name', ''):
                    is_hex_spiral = True
                elif isinstance(style, str) and 'HexSpiral' in style:
                    is_hex_spiral = True
            
            if len(dp_data.shape) == 3:
                Qy, Qx = dp_data.shape[1:]
                n_total = dp_data.shape[0]
                
                if is_hex_spiral and has_coords and nm_per_V is not None:
                    # Interpolate hex pattern to rectangular grid
                    target_size = max(6, int(np.sqrt(n_total) * 0.8))  # ~6-8 for 37 points
                    data_4d, grid_shape, scan_coords_nm = EnhancedHPLoader._interpolate_hex_to_grid(
                        dp_data, coord_data, nm_per_V, target_size, verbose
                    )
                    result.grid_shape = grid_shape
                    result.scan_coords_nm = scan_coords_nm
                    result.R_pixel_size_nm = (scan_coords_nm['x'][0, 1] - scan_coords_nm['x'][0, 0])
                    result.metadata['interpolated_from_hex'] = True
                    result.metadata['original_n_points'] = n_total
                else:
                    # Standard reshape for rectangular grids
                    data_4d = dp_data.reshape(tuple(grid_shape) + (Qy, Qx))
                    if verbose:
                        print(f"\n✓ Reshaped: {dp_data.shape} → {data_4d.shape}")
            else:
                data_4d = dp_data
            
            result.data = data_4d
            
            # ========== Q-space calibration from BF disk ==========
            if alpha_mrad is not None:
                bf_center, bf_radius, q_pixel_size = EnhancedHPLoader._calibrate_qspace_bf(
                    data_4d, alpha_mrad, verbose
                )
                result.bf_center_px = bf_center
                result.bf_radius_px = bf_radius
                result.Q_pixel_size_mrad = q_pixel_size
            
            # ========== Background subtraction ==========
            if subtract_background:
                data_bg, bg_pattern, bg_mask_r = EnhancedHPLoader._subtract_background(
                    data_4d,
                    background_percentile,
                    verbose,
                    center_px=background_center_px,
                    radii_px=background_radii_px,
                )
                result.data_bg_subtracted = data_bg
                result.background_pattern = bg_pattern
                result.background_mask_r = bg_mask_r
        
        # Store metadata
        result.metadata['nm_per_V'] = nm_per_V
        result.metadata['data_shape'] = result.data.shape
        
        if verbose:
            print(f"\n{'='*70}")
            print(f"✓ Load complete: {result.data.shape}")
            print(f"{'='*70}")
        
        return result
    
    # =========================================================================
    # INTERNAL METHODS
    # =========================================================================
    
    @staticmethod
    def _load_diffraction_data(f: h5py.File, verbose: bool) -> np.ndarray:
        """Load diffraction data from HDF5 file."""
        if verbose:
            print("\nSearching for diffraction data...")
        
        # Priority order (from supervisor's code)
        paths = ['diffraction/micrograph', 'data', 'diffraction/data']
        
        for path in paths:
            if path in f:
                dp_data = np.array(f[path])
                if verbose:
                    print(f"  ✓ Found at /{path}")
                    print(f"    Shape: {dp_data.shape}")
                    print(f"    Dtype: {dp_data.dtype}")
                    print(f"    Size: {dp_data.nbytes / 1024**2:.1f} MB")
                return dp_data
        
        raise HPFormatError(
            "No diffraction data found. Expected /diffraction/micrograph or /data"
        )
    
    @staticmethod
    def _load_coordinates(
        f: h5py.File, 
        verbose: bool
    ) -> Tuple[Optional[np.ndarray], bool]:
        """Load scan coordinates (in voltage units)."""
        if 'coords' in f:
            coord_data = np.array(f['coords'])
            if verbose:
                print(f"\n  ✓ Found coordinates at /coords")
                print(f"    Shape: {coord_data.shape}")
                print(f"    Units: VOLTS (requires nm_per_V conversion)")
            return coord_data, True
        else:
            if verbose:
                print(f"\n  ⚠ No coordinates found at /coords")
            return None, False
    
    @staticmethod
    def _parse_metadata(
        f: h5py.File,
        nm_per_V: Optional[float],
        use_metadata_calib: bool,
        verbose: bool
    ) -> Tuple[Dict, Optional[np.ndarray], Optional[float]]:
        """Parse JSON metadata from /attrs dataset."""
        metadata = {}
        grid_shape = None
        
        if 'attrs' not in f:
            if verbose:
                print(f"\n  ⚠ No metadata at /attrs")
            return metadata, grid_shape, nm_per_V
        
        try:
            att_str = np.bytes_(f['attrs']).decode('utf-8')
            att = json.loads(att_str)
            metadata['raw_attrs'] = att
            
            if verbose:
                print(f"\n  ✓ Parsed metadata from /attrs")
                print(f"    Keys: {list(att.keys())}")
            
            # Extract grid shape
            if 'meshParams' in att and 'shape' in att['meshParams']:
                grid_shape = np.array(att['meshParams']['shape'])
                if verbose:
                    print(f"    Grid shape: {grid_shape}")
            
            # Extract scan calibration
            if 'scanCalibration' in att and use_metadata_calib:
                scan_calib_m_per_V = float(att['scanCalibration'])
                nm_per_V_meta = scan_calib_m_per_V / 1e-9
                metadata['nm_per_V_metadata'] = nm_per_V_meta
                
                if nm_per_V is None:
                    nm_per_V = nm_per_V_meta
                    if verbose:
                        print(f"    Using metadata calibration: {nm_per_V:.4f} nm/V")
        
        except Exception as e:
            if verbose:
                print(f"\n  ⚠ Metadata parse error: {e}")
        
        return metadata, grid_shape, nm_per_V
    
    @staticmethod
    def _infer_grid_shape(
        dp_data: np.ndarray,
        coord_data: Optional[np.ndarray],
        has_coords: bool,
        verbose: bool
    ) -> np.ndarray:
        """Infer scan grid shape from data or coordinates."""
        if len(dp_data.shape) == 4:
            return np.array(dp_data.shape[:2])
        
        if len(dp_data.shape) == 3 and has_coords and coord_data is not None:
            n_total = dp_data.shape[0]
            
            # Try square
            n_sqrt = int(np.sqrt(n_total))
            if n_sqrt * n_sqrt == n_total:
                if verbose:
                    print(f"\n  ✓ Inferred square grid: {n_sqrt}×{n_sqrt}")
                return np.array([n_sqrt, n_sqrt])
            
            # Try from unique coordinate values
            c0 = np.round(coord_data[:, 0], decimals=6)
            c1 = np.round(coord_data[:, 1], decimals=6)
            n0 = np.unique(c0).size
            n1 = np.unique(c1).size
            
            if n0 * n1 == n_total:
                if verbose:
                    print(f"\n  ✓ Inferred rectangular grid: {n0}×{n1}")
                return np.array([n0, n1])
            
            # Fallback for non-rectangular (HexSpiral, etc)
            if verbose:
                print(f"\n  ⚠ Non-rectangular scan, using ({n_total}, 1)")
            return np.array([n_total, 1])
        
        raise HPFormatError("Cannot determine grid shape from data")
    
    @staticmethod
    def _transform_coordinates(
        coord_data: np.ndarray,
        nm_per_V: float,
        grid_shape: np.ndarray,
        verbose: bool
    ) -> Dict[str, np.ndarray]:
        """
        Transform voltage coordinates to physical nm.
        
        CRITICAL: This matches supervisor's transform exactly!
            x = nm_per_V * coords[:, 1]   (column swap)
            y = -nm_per_V * coords[:, 0]  (inverted Y)
        """
        scan_coords_nm = {
            "x": nm_per_V * coord_data[:, 1],
            "y": -1.0 * nm_per_V * coord_data[:, 0]
        }
        
        # Reshape to grid
        scan_coords_nm["x"] = scan_coords_nm["x"].reshape(tuple(grid_shape), order='C')
        scan_coords_nm["y"] = scan_coords_nm["y"].reshape(tuple(grid_shape), order='C')
        
        if verbose:
            print(f"\n  ✓ Transformed coordinates (V → nm)")
            print(f"    Calibration: {nm_per_V:.4f} nm/V")
            x_range = (scan_coords_nm['x'].min(), scan_coords_nm['x'].max())
            y_range = (scan_coords_nm['y'].min(), scan_coords_nm['y'].max())
            print(f"    X range: [{x_range[0]:.1f}, {x_range[1]:.1f}] nm")
            print(f"    Y range: [{y_range[0]:.1f}, {y_range[1]:.1f}] nm")
        
        return scan_coords_nm
    
    @staticmethod
    def _estimate_step_nm(scan_coords_nm: Dict[str, np.ndarray]) -> float:
        """Estimate scan step size from coordinate field."""
        x = np.asarray(scan_coords_nm["x"], dtype=float)
        y = np.asarray(scan_coords_nm["y"], dtype=float)
        
        # Compute step sizes along rows and columns
        dx_row = np.diff(x, axis=1)
        dy_row = np.diff(y, axis=1)
        step_row = np.sqrt(dx_row**2 + dy_row**2).ravel()
        
        dx_col = np.diff(x, axis=0)
        dy_col = np.diff(y, axis=0)
        step_col = np.sqrt(dx_col**2 + dy_col**2).ravel()
        
        all_steps = np.concatenate([step_row, step_col])
        valid_steps = all_steps[(np.isfinite(all_steps)) & (all_steps > 0)]
        
        if valid_steps.size == 0:
            return np.nan
        
        return float(np.median(valid_steps))
    
    @staticmethod
    def _calibrate_qspace_bf(
        data_4d: np.ndarray,
        alpha_mrad: float,
        verbose: bool
    ) -> Tuple[Tuple[float, float], float, float]:
        """
        Calibrate Q-space using BF disk radius and known convergence angle.
        
        Q_pixel_size = alpha_mrad / bf_radius_px
        """
        # Compute mean CBED
        mean_cbed = np.mean(data_4d, axis=(0, 1))
        
        # Find BF disk center using thresholded COM
        threshold = np.percentile(mean_cbed, 95)
        mask = mean_cbed > threshold
        
        y_idx, x_idx = np.indices(mean_cbed.shape)
        
        if mask.sum() > 0:
            cy = np.sum(y_idx * mask) / mask.sum()
            cx = np.sum(x_idx * mask) / mask.sum()
        else:
            cy, cx = np.array(mean_cbed.shape) / 2
        
        bf_center = (cy, cx)
        
        # Estimate BF radius from radial profile FWHM
        r = np.sqrt((y_idx - cy)**2 + (x_idx - cx)**2)
        r_max = int(min(mean_cbed.shape) / 2)
        
        radial_profile = np.zeros(r_max)
        for i in range(r_max):
            ring_mask = (r >= i) & (r < i + 1)
            if ring_mask.sum() > 0:
                radial_profile[i] = np.mean(mean_cbed[ring_mask])
        
        # Find FWHM
        half_max = radial_profile.max() / 2
        above_half = radial_profile > half_max
        
        if above_half.sum() > 0:
            bf_radius = float(np.where(above_half)[0][-1])
        else:
            bf_radius = min(mean_cbed.shape) * 0.1
        
        # Compute Q calibration
        q_pixel_size = alpha_mrad / bf_radius
        
        if verbose:
            print(f"\n  ✓ Q-space calibration (BF disk method)")
            print(f"    BF center: ({cy:.1f}, {cx:.1f}) px")
            print(f"    BF radius: {bf_radius:.1f} px")
            print(f"    Q pixel size: {q_pixel_size:.4f} mrad/px")
        
        return bf_center, bf_radius, q_pixel_size
    
    @staticmethod
    def _subtract_background(
        data_4d: np.ndarray,
        percentile: float,
        verbose: bool,
        center_px: Optional[Tuple[float, float]] = None,
        radii_px: Optional[Tuple[float, float]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Subtract background using Otsu thresholding.
        
        Based on supervisor's approach:
        1. Create virtual ADF image
        2. Use Otsu threshold to identify support (background) region
        3. Compute mean DP over background region
        4. Divide all patterns by background pattern
        """
        from scipy.ndimage import uniform_filter
        
        if verbose:
            print(f"\n  ✓ Applying background subtraction...")
        
        Ny, Nx, Qy, Qx = data_4d.shape

        # Create virtual ADF (sum over outer annulus)
        if center_px is None:
            center_q = np.array([Qy, Qx]) / 2
        else:
            center_q = np.array(center_px, dtype=float)
        y_q, x_q = np.indices((Qy, Qx))
        r_q = np.sqrt((y_q - center_q[0])**2 + (x_q - center_q[1])**2)

        # ADF annulus: supervisor-compatible manual geometry when provided
        if radii_px is None:
            r_inner = min(Qy, Qx) / 6
            r_outer = min(Qy, Qx) / 2
        else:
            r_inner = float(radii_px[0])
            r_outer = float(radii_px[1])
        adf_mask = (r_q >= r_inner) & (r_q <= r_outer)
        
        # Compute virtual ADF image
        adf_image = np.sum(data_4d[:, :, adf_mask], axis=-1)
        
        # Otsu threshold
        try:
            from skimage.filters import threshold_otsu
            thresh = threshold_otsu(adf_image)
        except ImportError:
            # Fallback: use percentile
            thresh = np.percentile(adf_image, percentile)
        
        # Background region = below threshold (support, not particles)
        bg_mask = adf_image < thresh

        if bg_mask.sum() < 10:
            warnings.warn("Too few background pixels, skipping subtraction")
            return data_4d, np.ones((Qy, Qx)), bg_mask
        
        # Compute mean background pattern
        bg_sum = np.zeros((Qy, Qx), dtype=np.float64)
        bg_count = 0
        
        for iy in range(Ny):
            for ix in range(Nx):
                if bg_mask[iy, ix]:
                    bg_sum += data_4d[iy, ix, :, :]
                    bg_count += 1
        
        bg_pattern = bg_sum / bg_count
        bg_pattern[bg_pattern == 0] = 1.0  # Avoid division by zero
        
        # Divide by background
        data_bg = data_4d.astype(np.float32) / bg_pattern.astype(np.float32)
        
        if verbose:
            print(f"    Background pixels: {bg_count} / {Ny*Nx}")
            print(f"    Background pattern range: [{bg_pattern.min():.1f}, {bg_pattern.max():.1f}]")
            print(f"    ADF center: ({center_q[0]:.1f}, {center_q[1]:.1f}) px")
            print(f"    ADF radii: [{r_inner:.1f}, {r_outer:.1f}] px")

        return data_bg, bg_pattern, bg_mask
    
    @staticmethod
    def _interpolate_hex_to_grid(
        dp_data: np.ndarray,
        coord_data: np.ndarray,
        nm_per_V: float,
        target_grid_size: int = 8,
        verbose: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """
        Interpolate hexagonal/irregular scan data onto a rectangular grid.
        
        Uses nearest-neighbor interpolation to map irregular scan positions
        to a regular grid suitable for py4DSTEM Parallax.
        
        Args:
            dp_data: Diffraction data (N_total, Qy, Qx)
            coord_data: Voltage coordinates (N_total, 2)
            nm_per_V: Calibration factor
            target_grid_size: Target grid dimension (will be square)
            verbose: Print diagnostic info
            
        Returns:
            Tuple of (interpolated_4d_data, grid_shape, scan_coords_nm)
        """
        from scipy.interpolate import griddata
        
        if verbose:
            print(f"\n  ✓ Interpolating HexSpiral → {target_grid_size}×{target_grid_size} grid...")
        
        n_total, Qy, Qx = dp_data.shape
        
        # Transform coordinates to nm (same as rectangular)
        x_nm = nm_per_V * coord_data[:, 1]
        y_nm = -1.0 * nm_per_V * coord_data[:, 0]
        
        # Create target rectangular grid
        x_min, x_max = x_nm.min(), x_nm.max()
        y_min, y_max = y_nm.min(), y_nm.max()
        
        # Make grid slightly inside the convex hull
        margin = 0.05
        x_range = x_max - x_min
        y_range = y_max - y_min
        
        x_grid = np.linspace(x_min + margin * x_range, x_max - margin * x_range, target_grid_size)
        y_grid = np.linspace(y_min + margin * y_range, y_max - margin * y_range, target_grid_size)
        
        X_grid, Y_grid = np.meshgrid(x_grid, y_grid)
        
        # Interpolate each pixel of diffraction pattern
        data_4d = np.zeros((target_grid_size, target_grid_size, Qy, Qx), dtype=dp_data.dtype)
        
        # For efficiency, interpolate in chunks by using nearest-neighbor for whole patterns
        points = np.column_stack([x_nm, y_nm])
        grid_points = np.column_stack([X_grid.ravel(), Y_grid.ravel()])
        
        # Find nearest neighbor for each grid point
        from scipy.spatial import cKDTree
        tree = cKDTree(points)
        _, indices = tree.query(grid_points)
        
        # Map patterns to grid
        for i, idx in enumerate(indices):
            iy, ix = divmod(i, target_grid_size)
            data_4d[iy, ix, :, :] = dp_data[idx, :, :]
        
        grid_shape = np.array([target_grid_size, target_grid_size])
        
        scan_coords_nm = {
            "x": X_grid,
            "y": Y_grid
        }
        
        if verbose:
            print(f"    Original: {n_total} hex points")
            print(f"    Interpolated: {target_grid_size}×{target_grid_size} = {target_grid_size**2} points")
            R_pixel = (x_grid[1] - x_grid[0] + y_grid[1] - y_grid[0]) / 2
            print(f"    R-space pixel size: {R_pixel:.4f} nm")
        
        return data_4d, grid_shape, scan_coords_nm
    
    # =========================================================================
    # UTILITY METHODS
    # =========================================================================
    
    @staticmethod
    def calibrate_from_ring(
        dataset: HPDataset,
        material: str = "Au",
        hkl: str = "111",
        ring_radius_px: Optional[float] = None,
        energy_keV: float = 200.0,
        verbose: bool = True
    ) -> float:
        """
        Calibrate Q-space using a known diffraction ring.
        
        Args:
            dataset: Loaded HPDataset
            material: Calibration material ("Au", "Si", "Pt", etc.)
            hkl: Miller indices string ("111", "220", etc.)
            ring_radius_px: Measured ring radius in pixels
            energy_keV: Beam energy in keV
            
        Returns:
            Q pixel size in mrad/pixel
        """
        if material not in CALIBRATION_RINGS:
            raise ValueError(f"Unknown material: {material}. "
                           f"Available: {list(CALIBRATION_RINGS.keys())}")
        
        if hkl not in CALIBRATION_RINGS[material]:
            raise ValueError(f"Unknown reflection {hkl} for {material}. "
                           f"Available: {list(CALIBRATION_RINGS[material].keys())}")
        
        ring = CALIBRATION_RINGS[material][hkl]
        d_spacing_nm = ring.d_spacing_nm
        
        if ring_radius_px is None:
            raise ValueError(
                "ring_radius_px is required. Measure the ring radius in pixels from "  
                "your diffraction pattern (e.g., using py4DSTEM or ImageJ)."
            )
        
        q_pixel_size = calibrate_qspace_from_ring(
            float(ring_radius_px), d_spacing_nm, energy_keV
        )
        
        dataset.Q_pixel_size_mrad = q_pixel_size
        
        if verbose:
            ring_angle = get_ring_angle_mrad(d_spacing_nm, energy_keV)
            print(f"\n  ✓ Q-space calibration (ring method)")
            print(f"    Ring: {material} {hkl}")
            print(f"    d-spacing: {d_spacing_nm:.4f} nm")
            print(f"    Ring angle: {ring_angle:.2f} mrad")
            print(f"    Ring radius: {ring_radius_px:.1f} px")
            print(f"    Q pixel size: {q_pixel_size:.4f} mrad/px")
        
        return q_pixel_size
    
    @staticmethod
    def inspect(filepath: Union[str, Path]) -> None:
        """Quick inspection of .hp file structure."""
        filepath = Path(filepath)
        
        print(f"\n{'='*70}")
        print(f"HP File Inspector: {filepath.name}")
        print(f"{'='*70}")
        
        with h5py.File(filepath, 'r') as f:
            print("\nHDF5 Structure:")
            
            def print_item(name, obj):
                if isinstance(obj, h5py.Dataset):
                    size_mb = obj.size * obj.dtype.itemsize / 1024**2
                    print(f"  {'Dataset':<10} /{name}")
                    print(f"    Shape: {obj.shape}, Dtype: {obj.dtype}, Size: {size_mb:.1f} MB")
                elif isinstance(obj, h5py.Group):
                    print(f"  {'Group':<10} /{name}/")
            
            f.visititems(print_item)
            
            print(f"\n{'='*70}")
            print("Format Check:")
            print(f"  /diffraction/micrograph: {'✓' if 'diffraction/micrograph' in f else '✗'}")
            print(f"  /coords:                 {'✓' if 'coords' in f else '✗'}")
            print(f"  /attrs:                  {'✓' if 'attrs' in f else '✗'}")
            print(f"{'='*70}")


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Enhanced HP file loader')
    parser.add_argument('filepath', type=str, help='Path to .hp file')
    parser.add_argument('--inspect', action='store_true', help='Inspect only (no load)')
    parser.add_argument('--alpha', type=float, default=None, help='Convergence semi-angle (mrad)')
    parser.add_argument('--background', action='store_true', help='Apply background subtraction')
    
    args = parser.parse_args()
    
    if args.inspect:
        EnhancedHPLoader.inspect(args.filepath)
    else:
        dataset = EnhancedHPLoader.load(
            args.filepath,
            alpha_mrad=args.alpha,
            subtract_background=args.background,
            verbose=True
        )
        print(f"\nData shape: {dataset.data.shape}")
        print(f"Data range: [{dataset.data.min():.1f}, {dataset.data.max():.1f}]")
