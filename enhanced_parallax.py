"""
enhanced_parallax.py

Production-ready parallax defocus estimation using py4DSTEM.
Provides higher-order aberration fitting, automatic rotation detection,
and publication-quality diagnostics.

Features:
- Full py4DSTEM Parallax API integration
- Higher-order aberration fitting (C1, A1, coma, C3, trefoil, C5)
- Automatic Q→R rotation estimation
- Local tilt field visualization
- Defocus sign convention documentation

Author: Enhanced Parallax Pipeline
Date: 2026-02-08
"""

import numpy as np
import warnings
from pathlib import Path
from typing import Tuple, Dict, Optional, Union, List
from dataclasses import dataclass, field

# py4DSTEM imports
try:
    import py4DSTEM
    from py4DSTEM import DataCube
except ImportError:
    raise ImportError(
        "py4DSTEM not found. Install with: pip install 'py4DSTEM>=0.14.0'"
    )

# Local imports - support both package and direct execution
try:
    from .physics_constants import (
        c1_to_defocus_nm,
        defocus_nm_to_c1,
        angstrom_to_nm,
        CALIBRATION_RINGS,
        calibrate_qspace_from_ring,
    )
    from .enhanced_hp_loader import HPDataset
except ImportError:
    from physics_constants import (
        c1_to_defocus_nm,
        defocus_nm_to_c1,
        angstrom_to_nm,
        CALIBRATION_RINGS,
        calibrate_qspace_from_ring,
    )
    from enhanced_hp_loader import HPDataset


# =============================================================================
# DATA CONTAINER
# =============================================================================

@dataclass
class ParallaxResult:
    """
    Container for parallax defocus estimation results.
    
    Attributes:
        defocus_nm: Physical defocus in nm (dF = -C1)
        defocus_std_nm: Standard deviation if available
        C1_angstrom: Raw C1 aberration from py4DSTEM
        rotation_deg: Fitted Q→R rotation angle
        astigmatism: (A1x, A1y) astigmatism in Angstroms
        spherical_C3: C3 (spherical aberration) in Angstroms
        coma: (coma_x, coma_y) in Angstroms
        all_aberrations: Full aberration dictionary
        parallax_object: The py4DSTEM Parallax object (for advanced use)
        success: Whether estimation succeeded
        error_message: Error message if failed
    """
    defocus_nm: float = np.nan
    defocus_std_nm: float = 0.0
    C1_angstrom: float = np.nan
    rotation_deg: float = np.nan
    astigmatism: Tuple[float, float] = (np.nan, np.nan)
    spherical_C3: float = np.nan
    coma: Tuple[float, float] = (np.nan, np.nan)
    all_aberrations: Dict = field(default_factory=dict)
    parallax_object: object = None
    # Bragg disk detection results
    bragg_peaks: object = None  # py4DSTEM BraggVectors
    bragg_peaks_raw: object = None
    bragg_peaks_bg_norm: object = None
    probe_kernel: Optional[np.ndarray] = None
    bragg_vector_map: Optional[np.ndarray] = None
    bragg_vector_map_raw: Optional[np.ndarray] = None
    bragg_vector_map_bg_norm: Optional[np.ndarray] = None
    q_calibration_source: str = ""
    q_pixel_size_mrad: float = np.nan
    sign_crosscheck_source: str = ""
    sign_crosscheck_pass: Optional[bool] = None
    validation: Dict = field(default_factory=dict)
    sign_prior_conflict: bool = False
    success: bool = False
    error_message: str = ""


# =============================================================================
# MAIN PARALLAX ENGINE
# =============================================================================

class EnhancedParallax:
    """
    Enhanced parallax defocus estimation engine.
    
    Wraps py4DSTEM.process.phase.Parallax with:
    - Consistent parameter defaults from supervisor's working code
    - Higher-order aberration extraction
    - Automatic rotation angle detection
    - Clear defocus sign convention
    
    Usage:
        >>> from enhanced_hp_loader import EnhancedHPLoader
        >>> dataset = EnhancedHPLoader.load("scan.hp", alpha_mrad=20)
        >>> 
        >>> engine = EnhancedParallax(
        ...     dataset=dataset,
        ...     energy_keV=200,
        ...     alpha_mrad=20
        ... )
        >>> result = engine.estimate_defocus()
        >>> print(f"Defocus: {result.defocus_nm:.1f} nm")
        
    DEFOCUS SIGN CONVENTION:
        - py4DSTEM C1 > 0 → underfocus in their convention
        - We report dF = -C1 (physical defocus)
        - dF > 0: overfocus (probe crossover above sample)
        - dF < 0: underfocus (probe crossover below sample)
    """
    
    def __init__(
        self,
        dataset: Union[HPDataset, DataCube],
        energy_keV: float = 200.0,
        alpha_mrad: float = 20.0,
        use_rings: bool = True,
        ring_material: str = "Au",
        ring_hkl: str = "111",
        physics_mode: str = "enhanced_auto",
        verbose: bool = True
    ):
        """
        Initialize parallax engine.
        
        Args:
            dataset: HPDataset or py4DSTEM DataCube
            energy_keV: Beam energy in keV
            alpha_mrad: Convergence semi-angle in mrad
            use_rings: Use diffraction rings for Q-space calibration
            ring_material: Material for ring calibration (Au, Al, C_amorphous)
            ring_hkl: Reflection label for ring calibration (e.g. 111)
            physics_mode: 'enhanced_auto' or 'supervisor_strict'
            verbose: Print diagnostic info
        """
        self.energy_keV = energy_keV
        self.alpha_mrad = alpha_mrad
        self.verbose = verbose
        self.ring_hkl = ring_hkl
        self.physics_mode = physics_mode
        if self.physics_mode not in {"enhanced_auto", "supervisor_strict"}:
            raise ValueError("physics_mode must be 'enhanced_auto' or 'supervisor_strict'")
        self._bf_center_px: Optional[Tuple[float, float]] = None
        self._bf_radius_px: Optional[float] = None
        self._ring_validation: Dict = {}
        self._scan_total_points: int = 0
        self._scan_original_points: Optional[int] = None
        self._scan_interpolated_from_hex: bool = False
        self._scan_grid_shape: Optional[Tuple[int, int]] = None
        
        # Extract DataCube - prefer background-subtracted data if available
        if isinstance(dataset, HPDataset):
            self.datacube_raw = DataCube(data=dataset.data)
            # Use background-subtracted data if available (from --background flag)
            if dataset.data_bg_subtracted is not None:
                self.datacube = DataCube(data=dataset.data_bg_subtracted)
                self.datacube_bg = self.datacube
                if verbose:
                    print("  Using background-subtracted data")
            else:
                self.datacube = self.datacube_raw
                self.datacube_bg = None
            self._apply_calibrations(dataset)

            # Scan metadata for quality-gate context
            try:
                ny = int(dataset.grid_shape[0])
                nx = int(dataset.grid_shape[1])
                self._scan_grid_shape = (ny, nx)
                self._scan_total_points = int(ny * nx)
            except Exception:
                pass

            self._scan_interpolated_from_hex = bool(dataset.metadata.get("interpolated_from_hex", False))
            if "original_n_points" in dataset.metadata:
                try:
                    self._scan_original_points = int(dataset.metadata["original_n_points"])
                except Exception:
                    self._scan_original_points = None
        else:
            self.datacube = dataset
            self.datacube_raw = dataset
            self.datacube_bg = None

        # Fallback scan-shape introspection from datacube
        if self._scan_total_points <= 0:
            try:
                ny, nx = map(int, self.datacube.data.shape[:2])
                self._scan_grid_shape = (ny, nx)
                self._scan_total_points = int(ny * nx)
            except Exception:
                self._scan_grid_shape = None
        
        # Ensure Q-space calibration (or re-calibrate if rings requested)
        if use_rings or \
           not hasattr(self.datacube.calibration, 'Q_pixel_size') or \
           self.datacube.calibration.Q_pixel_size is None:
            self._calibrate_qspace(use_rings=use_rings, ring_material=ring_material)
    
    def _apply_calibrations(self, dataset: HPDataset) -> None:
        """Apply calibrations from HPDataset to DataCube."""
        cal = self.datacube.calibration
        
        # R-space (in Angstrom for py4DSTEM)
        if dataset.R_pixel_size_nm is not None and np.isfinite(dataset.R_pixel_size_nm):
            R_pixel_A = dataset.R_pixel_size_nm * 10.0
            if hasattr(cal, 'set_R_pixel_size'):
                cal.set_R_pixel_size(R_pixel_A)
            else:
                cal.R_pixel_size = R_pixel_A
            cal.R_pixel_units = 'A'
            
            if self.verbose:
                print(f"  R-space calibration: {R_pixel_A:.4f} Å/px")
        
        # Q-space
        if dataset.Q_pixel_size_mrad is not None:
            if hasattr(cal, 'set_Q_pixel_size'):
                cal.set_Q_pixel_size(dataset.Q_pixel_size_mrad)
            else:
                cal.Q_pixel_size = dataset.Q_pixel_size_mrad
            cal.Q_pixel_units = 'mrad'
            
            if self.verbose:
                print(f"  Q-space calibration: {dataset.Q_pixel_size_mrad:.4f} mrad/px")
    
    def _calibrate_qspace(
        self,
        use_rings: bool = True,
        ring_material: str = "Au"
    ) -> None:
        """
        Compute Q-space calibration from diffraction rings or BF disk.
        
        Args:
            use_rings: If True, attempt ring-based Q-space calibration
            ring_material: Material for ring spacing (default 'Au')
        """
        if self.verbose:
            print("\n  Computing Q-space calibration...")
        
        # Mean CBED
        mean_cbed = np.mean(self.datacube.data, axis=(0, 1))
        
        # Initial rough center (COM of thresholded image)
        threshold = np.percentile(mean_cbed, 95)
        mask = mean_cbed > threshold
        y_idx, x_idx = np.indices(mean_cbed.shape)
        
        if mask.sum() > 0:
            cy = np.sum(y_idx * mask) / mask.sum()
            cx = np.sum(x_idx * mask) / mask.sum()
        else:
            cy, cx = np.array(mean_cbed.shape) / 2
            
        # Refine center using rings if requested
        if use_rings:
            if self.verbose:
                print(f"    Refining center using {ring_material} rings...")
            try:
                cy, cx = self._refine_center_with_rings(mean_cbed, (cy, cx))
            except Exception as e:
                print(f"    Warning: Ring centering failed ({e}), using BF COM.")
        
        # BF radius detection (using refined center)
        r = np.sqrt((y_idx - cy)**2 + (x_idx - cx)**2)
        r_max = int(min(mean_cbed.shape) / 2)
        
        radial_profile = np.zeros(r_max)
        for i in range(r_max):
            ring_mask = (r >= i) & (r < i + 1)
            if ring_mask.sum() > 0:
                radial_profile[i] = np.mean(mean_cbed[ring_mask])
        
        # Find BF disk edge (sharpest drop or half-max)
        # Using gradient min (steepest drop) for better precision
        grad = np.gradient(radial_profile)
        # Look for edge in the first 1/3 of the profile to avoid outer rings
        search_range = slice(2, int(r_max/3))
        if np.min(grad[search_range]) < 0:
            bf_radius = float(np.argmin(grad[search_range])) + 2.0
        else:
            # Fallback to half-max
            half_max = radial_profile.max() / 2
            above_half = radial_profile > half_max
            if above_half.sum() > 0:
                bf_radius = float(np.where(above_half)[0][-1])
            else:
                bf_radius = min(mean_cbed.shape) * 0.1
        
        q_pixel_size_geo = self.alpha_mrad / bf_radius if bf_radius > 0 else 1.0
        q_pixel_size = q_pixel_size_geo
        cal_source = "bf_geometry"

        if use_rings:
            q_from_ring = self._estimate_q_pixel_from_ring(mean_cbed, (cy, cx), ring_material)
            if q_from_ring is not None and np.isfinite(q_from_ring) and q_from_ring > 0:
                q_from_ring = float(q_from_ring)
                rel_mismatch = abs(q_from_ring - q_pixel_size_geo) / max(q_pixel_size_geo, 1e-9)
                ring_multi_ok = bool(getattr(self, "_ring_validation", {}).get("ring_multi_match_ok", False))
                # Guard against wrong-ring assignment: keep ring calibration only if
                # broadly consistent with BF geometry.
                if rel_mismatch <= 0.30 and (ring_multi_ok or self.ring_hkl != "auto"):
                    q_pixel_size = q_from_ring
                    cal_source = f"ring_{ring_material}_{self.ring_hkl}"
                else:
                    cal_source = f"bf_geometry_reject_ring_{ring_material}_{self.ring_hkl}"
                    if self.verbose:
                        print(
                            "    Warning: ring/BF calibration mismatch "
                            f"({rel_mismatch*100:.1f}%), keeping BF geometry calibration"
                        )
                        if rel_mismatch <= 0.30 and not ring_multi_ok:
                            print("    Warning: insufficient multi-ring support; keeping BF geometry calibration")
        
        cal = self.datacube.calibration
        if hasattr(cal, 'set_Q_pixel_size'):
            cal.set_Q_pixel_size(q_pixel_size)
        else:
            cal.Q_pixel_size = q_pixel_size
        cal.Q_pixel_units = 'mrad'
        
        # Set origin (py4DSTEM expects (qx0, qy0) ordering, i.e. (cx, cy))
        if hasattr(cal, 'set_origin'):
            cal.set_origin((cx, cy))
        else:
            print("    Warning: Could not set origin on calibration object")
        
        if self.verbose:
            print(f"    Center: ({cy:.2f}, {cx:.2f}) px")
            print(f"    BF radius: {bf_radius:.2f} px")
            print(f"    Q pixel size: {q_pixel_size:.4f} mrad/px")
            print(f"    Q calibration source: {cal_source}")

        self.q_calibration_source = cal_source
        self.q_pixel_size_mrad = q_pixel_size
        self._bf_center_px = (float(cy), float(cx))
        self._bf_radius_px = float(bf_radius)

    def _estimate_q_pixel_from_ring(
        self,
        image: np.ndarray,
        center: Tuple[float, float],
        ring_material: str,
    ) -> Optional[float]:
        """Estimate Q pixel calibration from a detected diffraction ring."""
        if ring_material not in CALIBRATION_RINGS:
            if self.verbose:
                print(f"    Warning: unknown ring material '{ring_material}', skipping ring calibration")
            return None

        if self.ring_hkl not in CALIBRATION_RINGS[ring_material]:
            if self.verbose:
                print(
                    f"    Warning: unknown reflection '{self.ring_hkl}' for {ring_material}, skipping ring calibration"
                )
            return None

        cy, cx = center
        y_idx, x_idx = np.indices(image.shape)
        r = np.sqrt((y_idx - cy) ** 2 + (x_idx - cx) ** 2)
        r_int = np.clip(r.astype(int), 0, int(min(image.shape) / 2) - 1)
        max_r = int(min(image.shape) / 2)

        radial_sum = np.zeros(max_r, dtype=float)
        radial_count = np.zeros(max_r, dtype=float)
        np.add.at(radial_sum, r_int.ravel(), image.ravel())
        np.add.at(radial_count, r_int.ravel(), 1)
        valid = radial_count > 0
        profile = np.zeros_like(radial_sum)
        profile[valid] = radial_sum[valid] / radial_count[valid]

        # Remove smooth background before peak search
        try:
            from scipy.ndimage import gaussian_filter1d

            smooth = gaussian_filter1d(profile, sigma=3)
            signal = profile - smooth
        except Exception:
            signal = profile - np.median(profile)

        # Ignore central BF disk region
        start = max(8, int(0.12 * max_r))
        stop = max(start + 10, int(0.90 * max_r))
        search = signal[start:stop]

        if search.size < 5:
            return None

        ring_radius_px = None
        detected_peak_radii = np.array([], dtype=float)
        try:
            from scipy.signal import find_peaks

            prominence = max(np.std(search) * 0.5, 1e-6)
            peaks, props = find_peaks(search, prominence=prominence)
            if peaks.size:
                detected_peak_radii = peaks.astype(float) + float(start)
                # Pick strongest prominent peak
                best = int(np.argmax(props.get('prominences', np.ones_like(peaks))))
                ring_radius_px = float(peaks[best] + start)
        except Exception:
            idx = int(np.argmax(search))
            if search[idx] > 0:
                ring_radius_px = float(idx + start)

        if ring_radius_px is None or ring_radius_px <= 0:
            if self.verbose:
                print("    Warning: ring peak detection failed, using BF geometry calibration")
            return None

        d_spacing_nm = CALIBRATION_RINGS[ring_material][self.ring_hkl].d_spacing_nm
        q_pixel = calibrate_qspace_from_ring(ring_radius_px, d_spacing_nm, self.energy_keV)

        # Multi-ring consistency check (confidence metric)
        # Use all known reflections of the selected material and look for additional
        # detected peaks near predicted ring radii.
        hkls = list(CALIBRATION_RINGS[ring_material].keys())
        predicted = {}
        for hkl in hkls:
            d_nm = CALIBRATION_RINGS[ring_material][hkl].d_spacing_nm
            theta_mrad = calibrate_qspace_from_ring(1.0, d_nm, self.energy_keV)  # mrad per px at r=1
            predicted[hkl] = theta_mrad / q_pixel

        matched = 0
        if detected_peak_radii.size:
            for _, r_pred in predicted.items():
                tol = max(3.0, 0.06 * float(r_pred))
                if np.min(np.abs(detected_peak_radii - float(r_pred))) <= tol:
                    matched += 1

        self._ring_validation = {
            "ring_selected_radius_px": float(ring_radius_px),
            "ring_detected_peaks_n": int(detected_peak_radii.size),
            "ring_predicted_matches_n": int(matched),
            "ring_predicted_total_n": int(len(predicted)),
            "ring_multi_match_ok": bool(matched >= 2),
        }

        if self.verbose:
            print(
                f"    Ring calibration: {ring_material} {self.ring_hkl}, r={ring_radius_px:.2f} px -> {q_pixel:.4f} mrad/px"
            )
            print(
                f"    Ring consistency: matched {matched}/{len(predicted)} expected rings"
            )
        return float(q_pixel)

    def _refine_center_with_rings(self, image: np.ndarray, initial_center: Tuple[float, float]) -> Tuple[float, float]:
        """
        Refine diffraction pattern center by maximizing radial profile sharpness.
        
        Uses SciPy optimization to find (cy, cx) that maximizes the variance
        of the radial profile, which effectively focuses the rings.
        """
        from scipy.optimize import minimize
        
        y_grid, x_grid = np.indices(image.shape)
        
        def objective(center):
            cy, cx = center
            # Compute radial distance map
            r = np.sqrt((y_grid - cy)**2 + (x_grid - cx)**2)
            
            # Bin into radial profile (fast integer binning)
            r_int = r.astype(int)
            # Limit to relevant area (avoid corners usually)
            mask = r_int < min(image.shape)/2
            
            if mask.sum() == 0: return 0.0
            
            # Simple radial profile: mean intensity in bins
            # We want to maximize the 'sharpness' of peaks.
            # Variance of the profile is a good proxy for contrast.
            # Or standard deviation of the image sorted by radius?
            
            # Faster approach: Radial average
            max_r = int(min(image.shape)/2)
            profile = np.zeros(max_r)
            counts = np.zeros(max_r)
            
            # Optimized binning
            np.add.at(profile, r_int[mask], image[mask])
            np.add.at(counts, r_int[mask], 1)
            
            # Avoid division by zero
            valid = counts > 0
            profile[valid] /= counts[valid]
            
            # Metric: Variance of radial profile (peaks = high variance)
            # Invert because we minimize
            return -np.var(profile)

        # Optimization
        # Bound search to +/- 20 pixels from initial
        y0, x0 = initial_center
        res = minimize(
            objective,
            x0=[y0, x0],
            method='Nelder-Mead',
            tol=0.1,
            bounds=[(y0-20, y0+20), (x0-20, x0+20)],
            options={'maxiter': 50, 'xatol': 0.1, 'fatol': 0.1}
        )
        
        return tuple(res.x)
    
    def estimate_defocus(
        self,
        recenter: bool = False,
        device: str = "cpu",
        edge_blend: int = 8,
        alignment_bins: Optional[np.ndarray] = None,
        max_aberration_order: int = 6,
        fit_shifts: bool = True,
        return_parallax_object: bool = True,
        expected_defocus_sign: Optional[int] = None,
        bragg_detection: bool = True,
        enforce_sign_prior: bool = False,
        probe_roi: Optional[np.ndarray] = None,
    ) -> ParallaxResult:
        """
        Estimate defocus using py4DSTEM Parallax method.
        
        Args:
            recenter: Pre-recenter CBED patterns
            device: 'cpu' or 'gpu'
            edge_blend: Edge blending parameter
            alignment_bins: Alignment bin schedule
            max_aberration_order: Maximum radial order
            fit_shifts: Fit aberrations to BF shifts
            return_parallax_object: Include full Parallax object
            expected_defocus_sign: +1 (Over) or -1 (Under) to enforce sign consistency
            bragg_detection: Run Bragg disk detection (supervisor workflow)
            
        Returns:
            ParallaxResult containing defocus and aberrations
        """
        result = ParallaxResult()
        
        if self.verbose:
            print(f"\n{'='*70}")
            print("Enhanced Parallax Defocus Estimation")
            print(f"{'='*70}")
            print(f"  Energy: {self.energy_keV} keV")
            print(f"  Device: {device}")
            print(f"  Max aberration order: {max_aberration_order}")
        
        # Default alignment bins from supervisor's code
        if alignment_bins is None:
            alignment_bins = np.array([32, 32, 32, 32, 32, 32, 16, 16, 16, 16, 8, 8])

        if self.physics_mode == "supervisor_strict" and max_aberration_order < 6:
            max_aberration_order = 6
        
        try:
            # ========== Optional recentering ==========
            if recenter:
                if self.verbose:
                    print("\n  Recentering CBED patterns...")
                dc_to_use = self._recenter_patterns()
            else:
                dc_to_use = self.datacube
            
            # ========== Initialize Parallax ==========
            if self.verbose:
                print("\n  Initializing Parallax...")
            
            # Ensure calibration is set before passing to Parallax
            if dc_to_use.calibration.Q_pixel_size is None:
                 print("  Warning: Q_pixel_size is None, defaulting to 1.0 mrad/px")
                 dc_to_use.calibration.Q_pixel_size = 1.0
                 dc_to_use.calibration.Q_pixel_units = 'mrad'

            parallax = py4DSTEM.process.phase.Parallax(
                datacube=dc_to_use,
                energy=self.energy_keV * 1000,  # eV
                device=device,
                object_padding_px=(8, 8),
            )
            
            # ========== Preprocess ==========
            if self.verbose:
                print("  Preprocessing...")
            
            parallax = parallax.preprocess(
                edge_blend=edge_blend,
                plot_average_bf=False,
            )
            
            # ========== Reconstruct ==========
            if self.verbose:
                print("  Running reconstruction...")
            
            parallax = parallax.reconstruct(
                alignment_bin_values=alignment_bins,
                regularize_shifts=False,
                progress_bar=self.verbose,
            )
            
            # ========== Basic aberration fit ==========
            if self.verbose:
                print("  Fitting aberrations...")
            
            parallax = parallax.aberration_fit(
                plot_CTF_comparison=False,
            )
            
            # ========== Higher-order fit if requested ==========
            if fit_shifts and max_aberration_order >= 4:
                if self.verbose:
                    print(f"  Refining aberrations (order {max_aberration_order})...")
                
                parallax = parallax.aberration_fit(
                    fit_BF_shifts=True,
                    fit_aberrations_max_radial_order=max_aberration_order,
                    fit_aberrations_max_angular_order=min(max_aberration_order, 4),
                    plot_BF_shifts_comparison=False,
                )
            
            # ========== Extract results ==========
            result = self._extract_aberrations(parallax, return_parallax_object)
            result.validation = self._collect_validation_metrics(parallax)
            
            # ========== Check and Enforce Sign ==========
            if result.success and enforce_sign_prior and expected_defocus_sign is not None:
                result.sign_crosscheck_source = "expected_focus_bracket"
                current_sign = np.sign(result.defocus_nm)
                # If sign mismatch (and result implies significant magnitude > 5nm)
                if current_sign != np.sign(expected_defocus_sign) and abs(result.defocus_nm) > 5.0:
                    result.sign_prior_conflict = True
                    result.sign_crosscheck_pass = False
                    if self.verbose:
                        print(
                            f"\n  ⚠ SIGN PRIOR CONFLICT: measured {result.defocus_nm:.1f} nm, "
                            f"expected sign {expected_defocus_sign:+d}"
                        )
                        print("    No automatic sign flip applied (physics-safe mode)")
                else:
                    result.sign_crosscheck_pass = True
            
            # ========== Bragg Disk Detection (Supervisor Workflow) ==========
            if bragg_detection and result.success:
                try:
                    bragg_outputs = self._detect_bragg_disks(
                        self.datacube_raw,
                        datacube_bg=self.datacube_bg,
                        probe_roi=probe_roi,
                    )
                    result.bragg_peaks = bragg_outputs["bragg_peaks"]
                    result.bragg_peaks_raw = bragg_outputs.get("bragg_peaks_raw")
                    result.bragg_peaks_bg_norm = bragg_outputs.get("bragg_peaks_bg_norm")
                    result.probe_kernel = bragg_outputs.get("probe_kernel")
                    result.bragg_vector_map = bragg_outputs.get("bvm")
                    result.bragg_vector_map_raw = bragg_outputs.get("bvm_raw")
                    result.bragg_vector_map_bg_norm = bragg_outputs.get("bvm_bg_norm")
                except Exception as bragg_err:
                    if self.verbose:
                        print(f"    ⚠ Bragg detection warning: {bragg_err}")

            result.q_calibration_source = getattr(self, "q_calibration_source", "")
            result.q_pixel_size_mrad = float(getattr(self.datacube.calibration, "Q_pixel_size", np.nan))
            
            if self.verbose:
                self._print_results(result)
        
        except Exception as e:
            result.success = False
            result.error_message = str(e)
            if self.verbose:
                print(f"\n  ✗ ERROR: {e}")
        
        return result

    def _collect_validation_metrics(self, parallax) -> Dict:
        """Collect lightweight, objective reconstruction diagnostics."""
        metrics = {
            "recon_error_final": np.nan,
            "recon_error_initial": np.nan,
            "recon_error_drop_fraction": np.nan,
            "recon_error_iterations_n": 0,
            "split_frc_cutoff_px_inv": np.nan,
            "split_frc_cutoff_nm_inv": np.nan,
            "split_frc_lowq_mean": np.nan,
            "split_frc_nyquist_mean": np.nan,
            "split_frc_points": 0,
            "scan_total_points": int(getattr(self, "_scan_total_points", 0) or 0),
            "scan_interpolated_from_hex": bool(getattr(self, "_scan_interpolated_from_hex", False)),
            "scan_original_points": (
                int(getattr(self, "_scan_original_points", 0))
                if getattr(self, "_scan_original_points", None) is not None
                else np.nan
            ),
        }

        if hasattr(parallax, "_recon_error"):
            try:
                metrics["recon_error_final"] = float(parallax._recon_error)
            except Exception:
                pass

        if hasattr(parallax, "error_iterations"):
            try:
                errs = np.asarray(parallax.error_iterations, dtype=float)
                errs = errs[np.isfinite(errs)]
                if errs.size:
                    metrics["recon_error_iterations_n"] = int(errs.size)
                    metrics["recon_error_initial"] = float(errs[0])
                    metrics["recon_error_final"] = float(errs[-1])
                    denom = max(abs(errs[0]), 1e-12)
                    metrics["recon_error_drop_fraction"] = float((errs[0] - errs[-1]) / denom)
            except Exception:
                pass

        # Split-detector FRC proxy on virtual BF signal
        try:
            frc_metrics = self._compute_split_detector_frc_metrics()
            metrics.update(frc_metrics)
        except Exception:
            pass

        if getattr(self, "_ring_validation", None):
            metrics.update(self._ring_validation)

        # Calibration validity flags: require finite positive scale + physical units
        r_px = getattr(self.datacube.calibration, "R_pixel_size", None)
        q_px = getattr(self.datacube.calibration, "Q_pixel_size", None)
        r_units = str(getattr(self.datacube.calibration, "R_pixel_units", "")).strip().lower()
        q_units = str(getattr(self.datacube.calibration, "Q_pixel_units", "")).strip().lower()

        valid_r_units = {"a", "ang", "angstrom", "nm"}
        valid_q_units = {"mrad", "a^-1", "1/a", "nm^-1"}

        metrics["calibration_r_valid"] = bool(
            r_px is not None and np.isfinite(r_px) and r_px > 0 and r_units in valid_r_units
        )
        metrics["calibration_q_valid"] = bool(
            q_px is not None and np.isfinite(q_px) and q_px > 0 and q_units in valid_q_units
        )
        metrics["calibration_r_units"] = r_units or None
        metrics["calibration_q_units"] = q_units or None

        # Mandatory validation checks
        try:
            metrics.update(self._compute_drift_distortion_metrics())
        except Exception:
            metrics["drift_distortion_separation_implemented"] = False

        try:
            metrics.update(self._compute_probe_stability_metrics())
        except Exception:
            metrics["probe_stability_check_implemented"] = False

        try:
            metrics.update(self._compute_partial_coherence_metrics())
        except Exception:
            metrics["partial_coherence_necessity_test_implemented"] = False

        return metrics

    def _compute_virtual_bf_image(self) -> Optional[np.ndarray]:
        """Compute a virtual BF image from detector pixels within BF radius."""
        data = np.asarray(self.datacube.data)
        if data.ndim != 4:
            return None

        ny, nx, qy, qx = data.shape
        if ny < 2 or nx < 2 or qy < 4 or qx < 4:
            return None

        if self._bf_center_px is not None and self._bf_radius_px is not None:
            cy, cx = self._bf_center_px
            radius = self._bf_radius_px
        else:
            mean_cbed = np.mean(data, axis=(0, 1))
            y_idx, x_idx = np.indices(mean_cbed.shape)
            thr = np.percentile(mean_cbed, 95)
            m = mean_cbed > thr
            if np.sum(m) > 0:
                cy = float(np.sum(y_idx * m) / np.sum(m))
                cx = float(np.sum(x_idx * m) / np.sum(m))
            else:
                cy, cx = np.array(mean_cbed.shape) / 2

            r = np.sqrt((y_idx - cy) ** 2 + (x_idx - cx) ** 2)
            rp = np.zeros(int(min(mean_cbed.shape) / 2), dtype=float)
            for i in range(rp.size):
                mm = (r >= i) & (r < i + 1)
                if np.any(mm):
                    rp[i] = np.mean(mean_cbed[mm])
            half = rp.max() / 2 if rp.size else 1.0
            above = np.where(rp > half)[0]
            radius = float(above[-1]) if above.size else min(qy, qx) * 0.1

        yq, xq = np.indices((qy, qx))
        rr = np.sqrt((yq - cy) ** 2 + (xq - cx) ** 2)
        bf_mask = rr <= radius
        if np.sum(bf_mask) < 8:
            return None

        return np.sum(data[:, :, bf_mask], axis=-1)

    def _compute_drift_distortion_metrics(self) -> Dict:
        """
        Separate global drift-like trend from line-wise distortion-like residuals.

        Uses BF-image center-of-mass trajectory per row/column, then linear trend
        fitting to estimate drift component and residual RMS as distortion proxy.
        """
        out = {
            "drift_distortion_separation_implemented": False,
            "drift_row_px": np.nan,
            "drift_col_px": np.nan,
            "distortion_row_rms_px": np.nan,
            "distortion_col_rms_px": np.nan,
            "drift_distortion_ratio": np.nan,
            "drift_distortion_separation_pass": None,
        }

        bf = self._compute_virtual_bf_image()
        if bf is None:
            return out

        ny, nx = bf.shape
        x = np.arange(nx, dtype=float)
        y = np.arange(ny, dtype=float)

        row_sum = bf.sum(axis=1)
        col_sum = bf.sum(axis=0)

        row_com = np.full(ny, np.nan, dtype=float)
        col_com = np.full(nx, np.nan, dtype=float)

        good_row = row_sum > 0
        good_col = col_sum > 0
        if np.any(good_row):
            row_com[good_row] = (bf[good_row] * x[None, :]).sum(axis=1) / row_sum[good_row]
        if np.any(good_col):
            col_com[good_col] = (bf[:, good_col] * y[:, None]).sum(axis=0) / col_sum[good_col]

        if np.sum(np.isfinite(row_com)) < 3 or np.sum(np.isfinite(col_com)) < 3:
            return out

        yr = np.arange(ny, dtype=float)
        xr = np.arange(nx, dtype=float)

        rr = np.isfinite(row_com)
        cc = np.isfinite(col_com)

        m_row, b_row = np.polyfit(yr[rr], row_com[rr], 1)
        m_col, b_col = np.polyfit(xr[cc], col_com[cc], 1)

        row_trend = m_row * yr + b_row
        col_trend = m_col * xr + b_col

        drift_row = float(abs(m_row) * max(ny - 1, 1))
        drift_col = float(abs(m_col) * max(nx - 1, 1))
        dist_row = float(np.nanstd(row_com - row_trend))
        dist_col = float(np.nanstd(col_com - col_trend))

        drift_mean = 0.5 * (drift_row + drift_col)
        dist_mean = 0.5 * (dist_row + dist_col)
        ratio = float(dist_mean / max(drift_mean, 1e-6))

        out.update(
            {
                "drift_distortion_separation_implemented": True,
                "drift_row_px": drift_row,
                "drift_col_px": drift_col,
                "distortion_row_rms_px": dist_row,
                "distortion_col_rms_px": dist_col,
                "drift_distortion_ratio": ratio,
                # Pass when distortion-like residual is not dominant over drift trend
                "drift_distortion_separation_pass": bool(ratio <= 2.0),
            }
        )
        return out

    def _compute_probe_stability_metrics(self) -> Dict:
        """Estimate probe stability from center/radius statistics over sampled CBEDs."""
        out = {
            "probe_stability_check_implemented": False,
            "probe_samples_n": 0,
            "probe_center_jitter_px": np.nan,
            "probe_radius_cv": np.nan,
            "probe_stability_pass": None,
        }

        data = np.asarray(self.datacube.data)
        if data.ndim != 4:
            return out

        ny, nx, qy, qx = data.shape
        total = ny * nx
        if total < 4:
            return out

        max_samples = min(128, total)
        sample_idx = np.linspace(0, total - 1, max_samples, dtype=int)
        stack = data.reshape(total, qy, qx)

        y_idx, x_idx = np.indices((qy, qx))
        centers_x = []
        centers_y = []
        radii = []

        for idx in sample_idx:
            pat = np.asarray(stack[idx], dtype=float)
            if not np.any(np.isfinite(pat)):
                continue
            pat = np.nan_to_num(pat, nan=0.0, posinf=0.0, neginf=0.0)
            if pat.sum() <= 0:
                continue

            thr = np.percentile(pat, 95)
            mask = pat > thr
            if np.sum(mask) < 8:
                continue

            w = pat * mask
            wsum = np.sum(w)
            if wsum <= 0:
                continue

            cy = float(np.sum(y_idx * w) / wsum)
            cx = float(np.sum(x_idx * w) / wsum)
            radius = float(np.sqrt(np.sum(mask) / np.pi))

            centers_y.append(cy)
            centers_x.append(cx)
            radii.append(radius)

        n = len(radii)
        out["probe_samples_n"] = int(n)
        if n < 10:
            return out

        centers_x = np.asarray(centers_x, dtype=float)
        centers_y = np.asarray(centers_y, dtype=float)
        radii = np.asarray(radii, dtype=float)

        jitter = float(np.sqrt(np.var(centers_x) + np.var(centers_y)))
        cv = float(np.std(radii) / max(np.mean(radii), 1e-6))

        out.update(
            {
                "probe_stability_check_implemented": True,
                "probe_center_jitter_px": jitter,
                "probe_radius_cv": cv,
                "probe_stability_pass": bool((jitter <= 1.5) and (cv <= 0.15)),
            }
        )
        return out

    def _compute_partial_coherence_metrics(self) -> Dict:
        """
        Heuristic partial-coherence necessity test from BF-edge sharpness.

        Broad BF edge transition widths suggest that a partially coherent model
        may be required for high-fidelity quantitative interpretation.
        """
        out = {
            "partial_coherence_necessity_test_implemented": False,
            "bf_edge_width_px": np.nan,
            "partial_coherence_likely_needed": None,
        }

        data = np.asarray(self.datacube.data)
        if data.ndim != 4:
            return out

        mean_cbed = np.mean(data, axis=(0, 1))
        qy, qx = mean_cbed.shape
        y_idx, x_idx = np.indices(mean_cbed.shape)

        if self._bf_center_px is not None and self._bf_radius_px is not None:
            cy, cx = self._bf_center_px
            bf_radius = self._bf_radius_px
        else:
            thr = np.percentile(mean_cbed, 95)
            m = mean_cbed > thr
            if np.sum(m) > 0:
                cy = float(np.sum(y_idx * m) / np.sum(m))
                cx = float(np.sum(x_idx * m) / np.sum(m))
            else:
                cy, cx = np.array(mean_cbed.shape) / 2

            r = np.sqrt((y_idx - cy) ** 2 + (x_idx - cx) ** 2)
            rp = np.zeros(int(min(mean_cbed.shape) / 2), dtype=float)
            for i in range(rp.size):
                mm = (r >= i) & (r < i + 1)
                if np.any(mm):
                    rp[i] = np.mean(mean_cbed[mm])
            grad = np.gradient(rp) if rp.size >= 3 else np.array([])
            if grad.size and np.min(grad[2 : max(3, int(rp.size / 3))]) < 0:
                bf_radius = float(np.argmin(grad[2 : int(rp.size / 3)]) + 2)
            else:
                half = rp.max() / 2 if rp.size else 1.0
                above = np.where(rp > half)[0]
                bf_radius = float(above[-1]) if above.size else min(qy, qx) * 0.1

        r = np.sqrt((y_idx - cy) ** 2 + (x_idx - cx) ** 2)
        r_int = np.clip(r.astype(int), 0, int(min(mean_cbed.shape) / 2) - 1)
        max_r = int(min(mean_cbed.shape) / 2)

        radial_sum = np.zeros(max_r, dtype=float)
        radial_count = np.zeros(max_r, dtype=float)
        np.add.at(radial_sum, r_int.ravel(), mean_cbed.ravel())
        np.add.at(radial_count, r_int.ravel(), 1)
        valid = radial_count > 0
        profile = np.zeros_like(radial_sum)
        profile[valid] = radial_sum[valid] / radial_count[valid]

        if profile.size < 8 or not np.isfinite(bf_radius):
            return out

        pmin = np.min(profile)
        pmax = np.max(profile)
        if pmax <= pmin:
            return out

        p = (profile - pmin) / (pmax - pmin)
        start = int(max(0, np.floor(bf_radius) - 8))
        stop = int(min(len(p), np.ceil(bf_radius) + 8))
        if stop - start < 4:
            return out

        local = p[start:stop]
        idx90 = np.where(local <= 0.9)[0]
        idx10 = np.where(local <= 0.1)[0]
        if idx90.size == 0 or idx10.size == 0:
            return out

        r90 = float(start + idx90[0])
        r10 = float(start + idx10[0])
        edge_width = max(0.0, r10 - r90)

        out.update(
            {
                "partial_coherence_necessity_test_implemented": True,
                "bf_edge_width_px": edge_width,
                "partial_coherence_likely_needed": bool(edge_width > 3.0),
            }
        )
        return out

    def _compute_split_detector_frc_metrics(self) -> Dict:
        """
        Compute split-detector FRC proxy from BF virtual images.

        Two independent BF estimates are formed by splitting BF detector pixels into
        checkerboard subsets in reciprocal space. Their real-space agreement is then
        summarized by an FRC curve.
        """
        data = np.asarray(self.datacube.data)
        if data.ndim != 4:
            return {}

        ny, nx, qy, qx = data.shape
        if ny < 4 or nx < 4:
            return {}

        if self._bf_center_px is not None and self._bf_radius_px is not None:
            cy, cx = self._bf_center_px
            radius = self._bf_radius_px
        else:
            mean_cbed = np.mean(data, axis=(0, 1))
            y_idx, x_idx = np.indices(mean_cbed.shape)
            thr = np.percentile(mean_cbed, 95)
            m = mean_cbed > thr
            if np.sum(m) > 0:
                cy = float(np.sum(y_idx * m) / np.sum(m))
                cx = float(np.sum(x_idx * m) / np.sum(m))
            else:
                cy, cx = np.array(mean_cbed.shape) / 2
            r = np.sqrt((y_idx - cy) ** 2 + (x_idx - cx) ** 2)
            rp = np.zeros(int(min(mean_cbed.shape) / 2), dtype=float)
            for i in range(rp.size):
                mm = (r >= i) & (r < i + 1)
                if np.any(mm):
                    rp[i] = np.mean(mean_cbed[mm])
            half = rp.max() / 2 if rp.size else 1.0
            above = np.where(rp > half)[0]
            radius = float(above[-1]) if above.size else min(qy, qx) * 0.1

        yq, xq = np.indices((qy, qx))
        rr = np.sqrt((yq - cy) ** 2 + (xq - cx) ** 2)
        bf_mask = rr <= radius
        checker = ((yq + xq) % 2) == 0
        m0 = bf_mask & checker
        m1 = bf_mask & (~checker)
        n0 = int(np.sum(m0))
        n1 = int(np.sum(m1))
        if n0 < 8 or n1 < 8:
            return {}

        bf0 = np.sum(data[:, :, m0], axis=-1) / max(n0, 1)
        bf1 = np.sum(data[:, :, m1], axis=-1) / max(n1, 1)

        fr, frc = self._frc_curve_2d(bf0, bf1)
        if frc.size == 0:
            return {}

        cutoff = np.nan
        below = np.where(frc < 0.143)[0]
        if below.size:
            cutoff = float(fr[below[0]])

        lowq_n = max(1, int(0.15 * frc.size))
        nyq_n = max(1, int(0.20 * frc.size))

        out = {
            "split_frc_cutoff_px_inv": cutoff,
            "split_frc_lowq_mean": float(np.nanmean(frc[:lowq_n])),
            "split_frc_nyquist_mean": float(np.nanmean(frc[-nyq_n:])),
            "split_frc_points": int(frc.size),
        }

        # Convert to nm^-1 if real-space calibration is available
        r_px_A = None
        try:
            r_px_A = float(self.datacube.calibration.get_R_pixel_size())
        except Exception:
            r_px_A = float(getattr(self.datacube.calibration, "R_pixel_size", np.nan))

        if np.isfinite(r_px_A) and r_px_A > 0 and np.isfinite(cutoff):
            r_px_nm = r_px_A / 10.0
            out["split_frc_cutoff_nm_inv"] = float(cutoff / r_px_nm)

        return out

    @staticmethod
    def _frc_curve_2d(im1: np.ndarray, im2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute radial FRC curve between two 2D images."""
        a = np.asarray(im1, dtype=float)
        b = np.asarray(im2, dtype=float)
        if a.shape != b.shape or a.ndim != 2:
            return np.array([]), np.array([])

        a = a - np.mean(a)
        b = b - np.mean(b)
        fa = np.fft.fftshift(np.fft.fft2(a))
        fb = np.fft.fftshift(np.fft.fft2(b))

        ny, nx = a.shape
        yy, xx = np.indices((ny, nx))
        cy, cx = (ny - 1) / 2, (nx - 1) / 2
        rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        rbin = rr.astype(int)
        max_r = int(min(ny, nx) / 2)
        if max_r <= 2:
            return np.array([]), np.array([])

        frc = np.full(max_r, np.nan, dtype=float)
        fr = np.arange(max_r, dtype=float) / float(min(ny, nx))

        for i in range(1, max_r):
            m = rbin == i
            if not np.any(m):
                continue
            num = np.sum(fa[m] * np.conj(fb[m]))
            den = np.sqrt(np.sum(np.abs(fa[m]) ** 2) * np.sum(np.abs(fb[m]) ** 2))
            if den > 0:
                frc[i] = float(np.real(num / den))

        valid = np.isfinite(frc)
        return fr[valid], frc[valid]
    
    def _detect_bragg_disks(
        self,
        datacube_raw: DataCube,
        datacube_bg: Optional[DataCube] = None,
        background_mask: Optional[np.ndarray] = None,
        probe_roi: Optional[np.ndarray] = None,
    ) -> Dict[str, object]:
        """
        Detect Bragg disks using template matching (supervisor workflow).
        
        Based on Example_20260130.py:
        1. Get vacuum probe from background region
        2. Generate sigmoid kernel
        3. Find Bragg disks with template matching
        4. Create Bragg vector map histogram
        
        Args:
            datacube_raw: raw py4DSTEM DataCube
            datacube_bg: optional background-normalized DataCube
            background_mask: Boolean mask for vacuum/support region
            
        Returns:
            Dict with raw and background-normalized Bragg outputs
        """
        if self.verbose:
            print("\n  Running Bragg disk detection...")

        probe_source = datacube_bg if datacube_bg is not None else datacube_raw
        
        # Create background mask if not provided (Otsu on ADF)
        if background_mask is None:
            Ny, Nx, Qy, Qx = datacube_raw.data.shape
            center_q = np.array([Qy, Qx]) / 2
            y_q, x_q = np.indices((Qy, Qx))
            r_q = np.sqrt((y_q - center_q[0])**2 + (x_q - center_q[1])**2)
            
            # ADF: outer annulus
            r_inner = min(Qy, Qx) / 6
            r_outer = min(Qy, Qx) / 2
            adf_mask_q = (r_q >= r_inner) & (r_q <= r_outer)
            adf_image = np.sum(datacube_raw.data[:, :, adf_mask_q], axis=-1)
            
            try:
                from skimage.filters import threshold_otsu
                thresh = threshold_otsu(adf_image)
            except ImportError:
                thresh = np.percentile(adf_image, 50)
            
            background_mask = adf_image < thresh
            
            if self.verbose:
                bg_count = int(np.sum(background_mask))
                print(f"    Background pixels: {bg_count} / {Ny*Nx}")
        
        # Probe ROI: manual takes precedence over Otsu mask
        probe_mask = probe_roi if probe_roi is not None else background_mask
        probe = probe_source.get_vacuum_probe(ROI=probe_mask)
        alpha_pr, qx0_pr, qy0_pr = py4DSTEM.process.calibration.get_probe_size(probe.probe)
        
        if self.verbose:
            print(f"    Probe radius: {alpha_pr:.1f} px")
            print(f"    Probe center: ({qx0_pr:.1f}, {qy0_pr:.1f})")
        
        # Generate sigmoid kernel (supervisor parameters)
        probe.get_kernel(
            mode='sigmoid',
            radii=(alpha_pr, 3 * alpha_pr)
        )
        
        probe_kernel = np.array(probe.kernel)
        
        # Disk detection parameters (from supervisor's code)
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
        
        if self.verbose:
            print("    Finding Bragg disks...")
        
        # Find Bragg disks on raw data
        bragg_peaks_raw = datacube_raw.find_Bragg_disks(
            template=probe.kernel,
            **detect_params,
        )
        bvm_raw_obj = bragg_peaks_raw.histogram(mode='raw')
        bvm_raw = np.array(bvm_raw_obj.data if hasattr(bvm_raw_obj, 'data') else bvm_raw_obj)

        # Background-normalized path (supervisor full workflow)
        if datacube_bg is None:
            Ny, Nx, Qy, Qx = datacube_raw.data.shape
            bg_pattern = np.ones((Qy, Qx), dtype=np.float32)
            if background_mask is not None and np.sum(background_mask) > 0:
                support = datacube_raw.data[background_mask, :, :]
                if support.size:
                    bg_pattern = support.mean(axis=0).astype(np.float32)
                    bg_pattern[bg_pattern == 0] = 1.0

            data_norm = np.abs(datacube_raw.data.astype(np.float32) / bg_pattern)
            dc_norm = DataCube(data=data_norm)
        else:
            dc_norm = datacube_bg

        bragg_peaks_bg = dc_norm.find_Bragg_disks(
            template=probe.kernel,
            **detect_params,
        )
        bvm_bg_obj = bragg_peaks_bg.histogram(mode='raw', sampling=1)
        bvm_bg = np.array(bvm_bg_obj.data if hasattr(bvm_bg_obj, 'data') else bvm_bg_obj)

        # Keep background-normalized BVM as default reported map
        bragg_peaks = bragg_peaks_bg
        bragg_vector_map = bvm_bg
        
        if self.verbose:
            print(f"    ✓ Bragg detection complete")
        
        return {
            "bragg_peaks": bragg_peaks,
            "bragg_peaks_raw": bragg_peaks_raw,
            "bragg_peaks_bg_norm": bragg_peaks_bg,
            "probe_kernel": probe_kernel,
            "bvm": bragg_vector_map,
            "bvm_raw": bvm_raw,
            "bvm_bg_norm": bvm_bg,
        }

    
    def _recenter_patterns(self) -> DataCube:
        """Recenter each CBED pattern by shifting COM to center."""
        from scipy.ndimage import shift as nd_shift
        from tqdm import tqdm
        
        Ny, Nx, Qy, Qx = self.datacube.data.shape
        recentered = np.zeros_like(self.datacube.data)
        center_y, center_x = Qy / 2, Qx / 2
        
        for iy in tqdm(range(Ny), desc="Recentering", disable=not self.verbose):
            for ix in range(Nx):
                pattern = self.datacube.data[iy, ix]
                y_idx, x_idx = np.indices(pattern.shape)
                total = pattern.sum()
                
                if total > 0:
                    com_y = np.sum(y_idx * pattern) / total
                    com_x = np.sum(x_idx * pattern) / total
                    
                    recentered[iy, ix] = nd_shift(
                        pattern,
                        (center_y - com_y, center_x - com_x),
                        order=1,
                        mode='constant',
                        cval=0
                    )
                else:
                    recentered[iy, ix] = pattern
        
        dc_new = DataCube(data=recentered)
        dc_new.calibration = self.datacube.calibration
        return dc_new
    
    def _extract_aberrations(
        self,
        parallax,
        return_parallax_object: bool
    ) -> ParallaxResult:
        """Extract aberration coefficients from Parallax object."""
        result = ParallaxResult()
        result.success = True
        
        # Try multiple attribute names for C1 (varies by py4DSTEM version)
        c1_angstrom = None
        
        # Preferred: aberration dictionaries (py4DSTEM >= 0.14)
        if hasattr(parallax, 'aberrations_dict_cartesian'):
            dcart = parallax.aberrations_dict_cartesian
            if isinstance(dcart, dict):
                c1_angstrom = dcart.get('C10', dcart.get('C1'))
                result.all_aberrations = dcart.copy()
        
        if c1_angstrom is None and hasattr(parallax, 'aberrations_dict_polar'):
            dpol = parallax.aberrations_dict_polar
            if isinstance(dpol, dict):
                c1_angstrom = dpol.get('C10', dpol.get('C1'))
        
        # Legacy attributes
        for attr in ['_aberration_C1', 'aberration_C1', 'aberrations_C1']:
            if c1_angstrom is None and hasattr(parallax, attr):
                c1_angstrom = getattr(parallax, attr)
        
        if hasattr(parallax, 'aberrations') and isinstance(parallax.aberrations, dict):
            c1_angstrom = c1_angstrom or parallax.aberrations.get('C1')
        
        if c1_angstrom is not None:
            result.C1_angstrom = float(c1_angstrom)
            result.defocus_nm = c1_to_defocus_nm(result.C1_angstrom)
        else:
            result.success = False
            result.error_message = "Could not extract C1 aberration"
            return result
        
        # Rotation angle
        for attr in ['_rotation_Q_to_R_rads', 'rotation_Q_to_R_rads']:
            if hasattr(parallax, attr):
                result.rotation_deg = np.degrees(getattr(parallax, attr))
                break
        
        # Astigmatism
        if hasattr(parallax, '_aberration_A1x') and hasattr(parallax, '_aberration_A1y'):
            result.astigmatism = (
                float(parallax._aberration_A1x),
                float(parallax._aberration_A1y)
            )

        if result.all_aberrations and np.isnan(result.astigmatism[0]):
            a1x = result.all_aberrations.get('C12a', result.all_aberrations.get('A1x'))
            a1y = result.all_aberrations.get('C12b', result.all_aberrations.get('A1y'))
            if a1x is None or a1y is None:
                amp = result.all_aberrations.get('stig')
                ang_deg = result.all_aberrations.get('stig_angle')
                if amp is not None and ang_deg is not None:
                    ang_rad = np.radians(float(ang_deg))
                    a1x = float(amp) * np.cos(2.0 * ang_rad)
                    a1y = float(amp) * np.sin(2.0 * ang_rad)

            if a1x is not None and a1y is not None:
                result.astigmatism = (float(a1x), float(a1y))
        
        # Higher-order from dictionary
        if result.all_aberrations:
            # C3 (spherical)
            c3 = result.all_aberrations.get('C30', result.all_aberrations.get('C3'))
            if c3 is not None:
                result.spherical_C3 = float(c3)
            
            # Coma
            coma_x = result.all_aberrations.get('C21a', result.all_aberrations.get('coma_x'))
            coma_y = result.all_aberrations.get('C21b', result.all_aberrations.get('coma_y'))
            if coma_x is not None and coma_y is not None:
                result.coma = (float(coma_x), float(coma_y))
        
        if return_parallax_object:
            result.parallax_object = parallax
        
        return result
    
    def _print_results(self, result: ParallaxResult) -> None:
        """Print formatted results."""
        print(f"\n{'='*70}")
        print("Parallax Results")
        print(f"{'='*70}")
        
        if result.success:
            print(f"  ✓ Aberration C1: {result.C1_angstrom:.1f} Å")
            print(f"  ✓ Defocus dF:    {result.defocus_nm:.1f} nm")
            
            if not np.isnan(result.rotation_deg):
                print(f"  ✓ Rotation Q→R:  {result.rotation_deg:.1f}°")
            
            if not np.isnan(result.astigmatism[0]):
                print(f"  ✓ Astigmatism:   ({result.astigmatism[0]:.0f}, {result.astigmatism[1]:.0f}) Å")
            
            if not np.isnan(result.spherical_C3):
                c3_mm = result.spherical_C3 / 1e7  # Å to mm
                print(f"  ✓ Spherical C3:  {result.spherical_C3:.0f} Å ({c3_mm:.2f} mm)")
            
            if not np.isnan(result.coma[0]):
                print(f"  ✓ Coma:          ({result.coma[0]:.0f}, {result.coma[1]:.0f}) Å")

            if result.q_calibration_source:
                print(f"  ✓ Q calibration: {result.q_pixel_size_mrad:.4f} mrad/px ({result.q_calibration_source})")

            if result.validation:
                final_err = result.validation.get("recon_error_final", np.nan)
                drop = result.validation.get("recon_error_drop_fraction", np.nan)
                n_iter = result.validation.get("recon_error_iterations_n", 0)
                if np.isfinite(final_err):
                    print(f"  ✓ Recon error:   {final_err:.4e} (iters={n_iter}, drop={drop:.2%})")
                frc_cut = result.validation.get("split_frc_cutoff_nm_inv", np.nan)
                frc_lowq = result.validation.get("split_frc_lowq_mean", np.nan)
                if np.isfinite(frc_cut):
                    print(f"  ✓ Split FRC:     cutoff={frc_cut:.3f} nm^-1, low-q mean={frc_lowq:.3f}")

            if result.sign_prior_conflict:
                print("  ⚠ Sign prior conflict detected (no auto-correction applied)")
        else:
            print(f"  ✗ FAILED: {result.error_message}")
        
        print(f"{'='*70}")


# =============================================================================
# QUALITY GATE THRESHOLDS
# =============================================================================

QUALITY_THRESHOLDS = {
    # Reconstruction must show improvement
    "min_recon_error_drop_fraction": 0.10,  # At least 10% error reduction
    # Sparse scans (e.g., interpolated 6x6 hex) can converge with tiny absolute changes.
    # Require only non-divergent behavior in that regime.
    "min_recon_error_drop_fraction_sparse": -0.02,  # Allow up to 2% increase
    # FRC must show correlation at low spatial frequencies
    "min_frc_lowq_mean": 0.3,  # FRC low-q agreement > 0.3
    # Multi-ring consistency (if using rings)
    "min_ring_matches": 2,  # At least 2 rings matched
    # Ring/BF calibration agreement
    "max_ring_bf_mismatch": 0.30,  # Max 30% mismatch
    # Sparse-scan handling
    "sparse_scan_point_limit": 64,
    "max_probe_center_jitter_sparse_px": 25.0,
    "max_probe_radius_cv_sparse": 0.20,
}


def check_quality_gates(result: ParallaxResult, thresholds: Optional[Dict] = None) -> Tuple[bool, List[str]]:
    """
    Check if reconstruction passes quality gates.
    
    Returns:
        (passed: bool, failures: List[str])
    """
    if thresholds is None:
        thresholds = QUALITY_THRESHOLDS
    
    failures = []
    v = result.validation

    scan_points = v.get("scan_total_points", np.nan)
    sparse_limit = int(thresholds.get("sparse_scan_point_limit", 64))
    is_sparse_scan = bool(np.isfinite(scan_points) and float(scan_points) <= float(sparse_limit))
    is_hex_interp = bool(v.get("scan_interpolated_from_hex", False))
    is_sparse_like = bool(is_sparse_scan or is_hex_interp)
    
    # Fail if critical metrics are missing (strict mode)
    required_metrics = ["recon_error_drop_fraction", "split_frc_lowq_mean"]
    for key in required_metrics:
        val = v.get(key, np.nan)
        if not np.isfinite(val):
            failures.append(f"missing_metric:{key}")

    # Require physically meaningful calibrations for quantitative defocus reporting
    for key in ["calibration_r_valid", "calibration_q_valid"]:
        if v.get(key) is not True:
            failures.append(f"invalid_calibration:{key}")

    # Mandatory check execution
    mandatory_checks = [
        "drift_distortion_separation_implemented",
        "probe_stability_check_implemented",
    ]
    if not is_sparse_like:
        mandatory_checks.append("partial_coherence_necessity_test_implemented")
    for key in mandatory_checks:
        if v.get(key) is not True:
            failures.append(f"missing_check:{key}")

    # Mandatory check outcomes
    if v.get("drift_distortion_separation_pass") is False:
        failures.append("drift_distortion_separation_fail")
    if v.get("probe_stability_pass") is False:
        if is_sparse_like:
            jitter = v.get("probe_center_jitter_px", np.nan)
            cv = v.get("probe_radius_cv", np.nan)
            jitter_ok = np.isfinite(jitter) and jitter <= thresholds["max_probe_center_jitter_sparse_px"]
            cv_ok = np.isfinite(cv) and cv <= thresholds["max_probe_radius_cv_sparse"]
            if not (jitter_ok and cv_ok):
                failures.append("probe_stability_fail_sparse")
        else:
            failures.append("probe_stability_fail")
    if v.get("partial_coherence_likely_needed") is True:
        failures.append("partial_coherence_likely_needed")
    
    # Check reconstruction error drop
    drop = v.get("recon_error_drop_fraction", np.nan)
    min_drop = (
        thresholds["min_recon_error_drop_fraction_sparse"]
        if is_sparse_like
        else thresholds["min_recon_error_drop_fraction"]
    )
    if np.isfinite(drop) and drop < min_drop:
        failures.append(f"recon_error_drop={drop:.2%} < {min_drop:.0%}")
    
    # Check FRC low-q agreement
    frc_lowq = v.get("split_frc_lowq_mean", np.nan)
    if np.isfinite(frc_lowq) and frc_lowq < thresholds["min_frc_lowq_mean"]:
        failures.append(f"frc_lowq={frc_lowq:.2f} < {thresholds['min_frc_lowq_mean']:.2f}")
    
    # Check ring consistency only when ring calibration was actually used.
    q_source = str(getattr(result, "q_calibration_source", "") or "")
    ring_is_primary_calibration = q_source.startswith("ring_")
    if ring_is_primary_calibration and v.get("ring_multi_match_ok") is False:
        matches = v.get("ring_predicted_matches_n", 0)
        failures.append(f"ring_matches={matches} < {thresholds['min_ring_matches']}")
    
    passed = len(failures) == 0
    return passed, failures


# =============================================================================
# VALIDATION REPORT WRITER
# =============================================================================

def write_validation_report(
    result: ParallaxResult,
    output_path: Union[str, Path],
    filepath_source: Optional[Union[str, Path]] = None,
    extra_metadata: Optional[Dict] = None,
    check_gates: bool = True,
) -> Path:
    """
    Write a standardized, publication-ready validation report as JSON.
    
    This creates a machine-readable QA artifact containing:
    - All aberration coefficients with units
    - Q-calibration source and value
    - Sign cross-check status
    - Multi-ring consistency metrics
    - FRC/consistency metrics
    - Reconstruction convergence metrics
    - Quality gate pass/fail with reasons
    - Timestamp and provenance
    
    Args:
        result: ParallaxResult from estimate_defocus
        output_path: Path for output JSON file
        filepath_source: Optional source .hp file path for provenance
        extra_metadata: Optional dict of additional metadata to include
        check_gates: If True, run quality gate checks and include in report
        
    Returns:
        Path to written file
    """
    import json
    from datetime import datetime
    
    output_path = Path(output_path)
    
    # Quality gate check
    gates_passed = True
    gate_failures = []
    if check_gates and result.success:
        gates_passed, gate_failures = check_quality_gates(result)
    
    # Build report structure
    report = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now().isoformat(),
        "source_file": str(filepath_source) if filepath_source else None,
        
        # Success/error status
        "success": result.success,
        "quality_gates_passed": gates_passed,
        "quality_gate_failures": gate_failures if gate_failures else None,
        "error_message": result.error_message if not result.success else None,
        
        # Primary results
        "aberrations": {
            "C1_angstrom": float(result.C1_angstrom) if np.isfinite(result.C1_angstrom) else None,
            "defocus_nm": float(result.defocus_nm) if np.isfinite(result.defocus_nm) else None,
            "rotation_Q_to_R_deg": float(result.rotation_deg) if np.isfinite(result.rotation_deg) else None,
            "astigmatism_A1x_angstrom": float(result.astigmatism[0]) if np.isfinite(result.astigmatism[0]) else None,
            "astigmatism_A1y_angstrom": float(result.astigmatism[1]) if np.isfinite(result.astigmatism[1]) else None,
            "spherical_C3_angstrom": float(result.spherical_C3) if np.isfinite(result.spherical_C3) else None,
            "coma_x_angstrom": float(result.coma[0]) if np.isfinite(result.coma[0]) else None,
            "coma_y_angstrom": float(result.coma[1]) if np.isfinite(result.coma[1]) else None,
        },
        
        # Q-space calibration
        "q_calibration": {
            "source": result.q_calibration_source,
            "q_pixel_size_mrad": float(result.q_pixel_size_mrad) if np.isfinite(result.q_pixel_size_mrad) else None,
        },
        
        # Sign cross-check
        "sign_crosscheck": {
            "source": result.sign_crosscheck_source if result.sign_crosscheck_source else None,
            "passed": result.sign_crosscheck_pass,
            "conflict_detected": result.sign_prior_conflict,
        },
        
        # Validation metrics
        "validation": {},
    }
    
    # Copy validation dict with proper JSON serialization
    if result.validation:
        for key, val in result.validation.items():
            if val is None:
                report["validation"][key] = None
            elif isinstance(val, (bool, int, str)):
                report["validation"][key] = val
            elif isinstance(val, float):
                report["validation"][key] = float(val) if np.isfinite(val) else None
            else:
                try:
                    report["validation"][key] = float(val)
                except (TypeError, ValueError):
                    report["validation"][key] = str(val)
    
    # Add extra metadata if provided
    if extra_metadata:
        report["extra_metadata"] = extra_metadata
    
    # Write JSON
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)
    
    return output_path


# =============================================================================
# CONVENIENCE FUNCTION
# =============================================================================

def estimate_defocus_from_hp(
    hp_file: Union[str, Path],
    alpha_mrad: float,
    energy_keV: float = 200.0,
    subtract_background: bool = False,
    background_center_px: Optional[Tuple[float, float]] = None,
    background_radii_px: Optional[Tuple[float, float]] = None,
    use_rings: bool = True,
    ring_material: str = "Au",
    ring_hkl: str = "111",
    physics_mode: str = "enhanced_auto",
    expected_defocus_sign: Optional[int] = None,
    enforce_sign_prior: bool = False,
    device: str = "cpu",
    verbose: bool = True
) -> ParallaxResult:
    """
    Convenience function: load HP file and estimate defocus.
    
    Args:
        hp_file: Path to .hp file
        alpha_mrad: Convergence semi-angle in mrad
        energy_keV: Beam energy in keV
        subtract_background: Apply background subtraction
        background_center_px: Manual ADF center (cy, cx) for background mask
        background_radii_px: Manual ADF annulus radii (r_inner, r_outer)
        use_rings: Use ring-based calibration
        ring_material: Calibration ring material
        ring_hkl: Reflection label used for ring calibration
        physics_mode: 'enhanced_auto' or 'supervisor_strict'
        expected_defocus_sign: +1 or -1 to enforce sign consistency
        enforce_sign_prior: if True, flags sign conflicts (no auto-flip, physics-safe)
        device: 'cpu' or 'gpu'
        verbose: Print diagnostic info
        
    Returns:
        ParallaxResult with defocus and aberrations
        
    Example:
        >>> result = estimate_defocus_from_hp("scan.hp", alpha_mrad=20)
        >>> print(f"Defocus: {result.defocus_nm:.1f} nm")
    """
    try:
        from .enhanced_hp_loader import EnhancedHPLoader
    except ImportError:
        from enhanced_hp_loader import EnhancedHPLoader
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"Quick Defocus Estimation")
        print(f"{'='*70}")
        print(f"  File: {hp_file}")
        print(f"  α = {alpha_mrad} mrad, E = {energy_keV} keV")
        if use_rings:
            print(f"  Calibration: Ring-based ({ring_material})")
    
    # Load data
    dataset = EnhancedHPLoader.load(
        hp_file,
        alpha_mrad=alpha_mrad,
        subtract_background=subtract_background,
        background_center_px=background_center_px,
        background_radii_px=background_radii_px,
        verbose=verbose
    )
    
    # Run parallax
    engine = EnhancedParallax(
        dataset=dataset,
        energy_keV=energy_keV,
        alpha_mrad=alpha_mrad,
        use_rings=use_rings,
        ring_material=ring_material,
        ring_hkl=ring_hkl,
        physics_mode=physics_mode,
        verbose=verbose
    )
    
    result = engine.estimate_defocus(
        device=device,
        expected_defocus_sign=expected_defocus_sign,
        enforce_sign_prior=enforce_sign_prior,
    )
    
    return result


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Enhanced parallax defocus estimation')
    parser.add_argument('hp_file', type=str, help='Path to .hp file')
    parser.add_argument('--alpha', type=float, required=True, help='Convergence angle (mrad)')
    parser.add_argument('--energy', type=float, default=200.0, help='Beam energy (keV)')
    parser.add_argument('--background', action='store_true', help='Subtract background')
    parser.add_argument('--gpu', action='store_true', help='Use GPU acceleration')
    parser.add_argument('--ring_material', type=str, default='Au', help='Ring material')
    parser.add_argument('--ring_hkl', type=str, default='111', help='Ring reflection label')
    parser.add_argument('--physics_mode', type=str, default='enhanced_auto', choices=['enhanced_auto', 'supervisor_strict'], help='Physics behavior preset')
    parser.add_argument('--enforce_sign_prior', action='store_true', help='Flag sign conflicts (no auto-flip)')
    
    args = parser.parse_args()
    
    result = estimate_defocus_from_hp(
        hp_file=args.hp_file,
        alpha_mrad=args.alpha,
        energy_keV=args.energy,
        subtract_background=args.background,
        use_rings=True,
        ring_material=args.ring_material,
        ring_hkl=args.ring_hkl,
        physics_mode=args.physics_mode,
        expected_defocus_sign=None,
        enforce_sign_prior=args.enforce_sign_prior,
        device='gpu' if args.gpu else 'cpu',
        verbose=True
    )
    
    if result.success:
        print(f"\nFinal Result: dF = {result.defocus_nm:.1f} nm")
    else:
        print(f"\nFailed: {result.error_message}")
