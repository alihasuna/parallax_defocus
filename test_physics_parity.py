import numpy as np

try:
    from .physics_constants import (
        electron_wavelength_m,
        calibrate_qspace_from_ring,
        get_ring_angle_mrad,
        c1_to_defocus_nm,
        defocus_nm_to_c1,
    )
    from .enhanced_hp_loader import EnhancedHPLoader
    from .enhanced_parallax import EnhancedParallax
except ImportError:
    from physics_constants import (
        electron_wavelength_m,
        calibrate_qspace_from_ring,
        get_ring_angle_mrad,
        c1_to_defocus_nm,
        defocus_nm_to_c1,
    )
    from enhanced_hp_loader import EnhancedHPLoader
    from enhanced_parallax import EnhancedParallax


def test_relativistic_wavelength_200kev():
    lam = electron_wavelength_m(200.0)
    # Reference: ~2.5079 pm at 200 keV
    assert np.isclose(lam * 1e12, 2.5079, atol=0.01)


def test_relativistic_wavelength_20kev():
    lam = electron_wavelength_m(20.0)
    # Reference: ~8.5885 pm at 20 keV
    assert np.isclose(lam * 1e12, 8.5885, atol=0.03)


def test_coordinate_transform_matches_supervisor():
    coords_v = np.array([
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
        [7.0, 8.0],
    ])
    out = EnhancedHPLoader._transform_coordinates(
        coord_data=coords_v,
        nm_per_V=10.0,
        grid_shape=np.array([2, 2]),
        verbose=False,
    )
    assert np.allclose(out["x"], np.array([[20.0, 40.0], [60.0, 80.0]]))
    assert np.allclose(out["y"], np.array([[-10.0, -30.0], [-50.0, -70.0]]))


def test_ring_q_calibration_formula():
    # If ring radius doubles, q/px halves.
    q1 = calibrate_qspace_from_ring(40.0, 0.2355, 200.0)
    q2 = calibrate_qspace_from_ring(80.0, 0.2355, 200.0)
    assert np.isclose(q1 / q2, 2.0, atol=1e-6)


def test_ring_angle_matches_scattering_angle_not_bragg_half_angle():
    # Au(111) at 200 keV should be ~10.65 mrad (alpha ~= lambda/d),
    # not ~5.32 mrad (which would be theta_B).
    angle_mrad = get_ring_angle_mrad(0.2355, 200.0)
    assert np.isclose(angle_mrad, 10.65, atol=0.1)


def test_defocus_sign_convention():
    c1 = 1000.0  # Angstrom
    df = c1_to_defocus_nm(c1)
    assert np.isclose(df, -100.0)
    assert np.isclose(defocus_nm_to_c1(df), c1)


def test_frc_curve_identical_images_high_correlation():
    rng = np.random.default_rng(0)
    im = rng.normal(size=(64, 64))
    fr, frc = EnhancedParallax._frc_curve_2d(im, im)
    assert fr.size > 10
    assert np.nanmean(frc[:10]) > 0.95


def test_frc_curve_independent_noise_low_correlation():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(64, 64))
    b = rng.normal(size=(64, 64))
    fr, frc = EnhancedParallax._frc_curve_2d(a, b)
    assert fr.size > 10
    assert abs(np.nanmean(frc[:10])) < 0.4


def test_quality_gates_reject_low_frc():
    """Quality gate should fail when FRC is low (Test B: null-data rejection)."""
    try:
        from .enhanced_parallax import check_quality_gates, ParallaxResult
    except ImportError:
        from enhanced_parallax import check_quality_gates, ParallaxResult
    
    # Simulate a result with poor FRC
    result = ParallaxResult()
    result.success = True
    result.validation = {
        "recon_error_drop_fraction": 0.05,  # Below 10% threshold
        "split_frc_lowq_mean": 0.1,  # Below 0.3 threshold
    }
    
    passed, failures = check_quality_gates(result)
    assert not passed
    assert len(failures) >= 2  # Both should fail


def test_cli_import_integrity():
    """Test A: CLI should import without error."""
    import subprocess
    import sys
    result = subprocess.run(
        [sys.executable, "run_defocus_pipeline.py", "--help"],
        capture_output=True,
        text=True,
        cwd="/Users/hussienballouk/defocusandrotation/image_plane/enhanced"
    )
    assert result.returncode == 0
    assert "single" in result.stdout
    assert "batch" in result.stdout


def test_quality_gates_fail_on_missing_metrics():
    """QA should fail when required metrics are NaN (null-metric falsification)."""
    try:
        from .enhanced_parallax import check_quality_gates, ParallaxResult
    except ImportError:
        from enhanced_parallax import check_quality_gates, ParallaxResult
    
    result = ParallaxResult()
    result.success = True
    result.validation = {}  # Empty = all metrics missing
    passed, failures = check_quality_gates(result)
    assert not passed
    assert any("missing_metric" in f for f in failures)


def test_quality_gates_pass_with_good_metrics():
    """QA should pass when metrics are above thresholds."""
    try:
        from .enhanced_parallax import check_quality_gates, ParallaxResult
    except ImportError:
        from enhanced_parallax import check_quality_gates, ParallaxResult
    
    result = ParallaxResult()
    result.success = True
    result.validation = {
        "recon_error_drop_fraction": 0.50,  # Well above 10% threshold
        "split_frc_lowq_mean": 0.8,  # Well above 0.3 threshold
        "calibration_r_valid": True,
        "calibration_q_valid": True,
        "drift_distortion_separation_implemented": True,
        "probe_stability_check_implemented": True,
        "partial_coherence_necessity_test_implemented": True,
        "drift_distortion_separation_pass": True,
        "probe_stability_pass": True,
        "partial_coherence_likely_needed": False,
    }
    passed, failures = check_quality_gates(result)
    assert passed
    assert len(failures) == 0


def test_validation_includes_calibration_flags():
    """Validation dict should include calibration validity flags."""
    try:
        from .enhanced_parallax import EnhancedParallax
    except ImportError:
        from enhanced_parallax import EnhancedParallax
    
    # Create minimal synthetic DataCube
    from py4DSTEM import DataCube
    data = np.random.rand(4, 4, 64, 64).astype(np.float32)
    dc = DataCube(data=data)
    
    engine = EnhancedParallax(
        dataset=dc,
        energy_keV=200.0,
        alpha_mrad=20.0,
        use_rings=False,
        verbose=False
    )
    
    # Access validation method directly
    class MockParallax:
        pass
    mock = MockParallax()
    metrics = engine._collect_validation_metrics(mock)
    
    assert "calibration_r_valid" in metrics
    assert "calibration_q_valid" in metrics
    assert "drift_distortion_separation_implemented" in metrics
    # Default py4DSTEM calibration is in pixels, not physical units.
    assert metrics["calibration_r_valid"] is False
    assert metrics["calibration_q_valid"] is False


def test_q_origin_order_matches_py4dstem_qx_qy():
    """Q origin should be set in (qx0, qy0) = (cx, cy) order."""
    try:
        from .enhanced_parallax import EnhancedParallax
    except ImportError:
        from enhanced_parallax import EnhancedParallax

    from py4DSTEM import DataCube

    # Use non-square detector shape so (cx, cy) differs from (cy, cx).
    data = np.zeros((4, 4, 60, 80), dtype=np.float32)
    dc = DataCube(data=data)

    engine = EnhancedParallax(
        dataset=dc,
        energy_keV=200.0,
        alpha_mrad=20.0,
        use_rings=False,
        verbose=False,
    )

    captured = {}
    cal = engine.datacube.calibration
    original_set_origin = cal.set_origin

    def _spy_set_origin(origin):
        captured["origin"] = tuple(float(v) for v in origin)
        return original_set_origin(origin)

    cal.set_origin = _spy_set_origin
    engine._calibrate_qspace(use_rings=False)

    assert "origin" in captured
    assert np.allclose(captured["origin"], (40.0, 30.0))
