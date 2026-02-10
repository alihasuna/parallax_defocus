"""
run_defocus_pipeline.py

Unified CLI for the Enhanced Parallax Defocus Pipeline.
Provides single-file analysis, batch processing, and diagnostics.

Usage:
    python run_defocus_pipeline.py single --hp_file scan.hp --alpha 20
    python run_defocus_pipeline.py batch --data_root ./data --alpha 20 --out results/
    python run_defocus_pipeline.py diagnose --hp_file scan.hp --alpha 20

Author: Enhanced Parallax Pipeline
Date: 2026-02-08
"""

import argparse
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime

# Local imports - handle both package and direct execution
try:
    from enhanced_hp_loader import EnhancedHPLoader, HPDataset
    from enhanced_parallax import EnhancedParallax, ParallaxResult, estimate_defocus_from_hp, write_validation_report
    from diagnostics import generate_diagnostics, plot_defocus_vs_current
    from physics_constants import c1_to_defocus_nm
except ImportError:
    from .enhanced_hp_loader import EnhancedHPLoader, HPDataset
    from .enhanced_parallax import EnhancedParallax, ParallaxResult, estimate_defocus_from_hp, write_validation_report
    from .diagnostics import generate_diagnostics, plot_defocus_vs_current
    from .physics_constants import c1_to_defocus_nm


# =============================================================================
# SINGLE FILE ANALYSIS
# =============================================================================

def run_single(args) -> None:
    """Process a single .hp file."""
    print(f"\n{'='*70}")
    print("SINGLE FILE DEFOCUS ESTIMATION")
    print(f"{'='*70}")
    
    hp_file = Path(args.hp_file)
    output_dir = Path(args.out) if args.out else hp_file.parent / "defocus_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    dataset = EnhancedHPLoader.load(
        hp_file,
        alpha_mrad=args.alpha,
        subtract_background=args.background,
        background_center_px=tuple(args.bg_center) if args.bg_center else None,
        background_radii_px=tuple(args.bg_radii) if args.bg_radii else None,
        verbose=True
    )
    
    # Infer expected sign from filename (optional prior)
    expected_sign = None
    if args.enforce_sign_prior:
        fname_lower = hp_file.name.lower()
        if 'over' in fname_lower and 'under' not in fname_lower:
            expected_sign = 1
        elif 'under' in fname_lower and 'over' not in fname_lower:
            expected_sign = -1
    print(
        f"  Expected sign prior: {expected_sign} "
        f"({'Over' if expected_sign==1 else 'Under' if expected_sign==-1 else 'None'})"
    )
    
    # Run parallax
    engine = EnhancedParallax(
        dataset=dataset,
        energy_keV=args.energy,
        alpha_mrad=args.alpha,
        use_rings=args.calibrate_ring,
        ring_material=args.ring_material,
        ring_hkl=args.ring_hkl,
        physics_mode=args.physics_mode,
        verbose=True
    )
    
    result = engine.estimate_defocus(
        device='gpu' if args.gpu else 'cpu',
        max_aberration_order=args.max_order,
        expected_defocus_sign=expected_sign,
        enforce_sign_prior=args.enforce_sign_prior,
    )
    
    # Save results
    if result.success:
        results_dict = {
            'file': str(hp_file),
            'defocus_nm': result.defocus_nm,
            'C1_angstrom': result.C1_angstrom,
            'rotation_deg': result.rotation_deg,
            'q_pixel_size_mrad': result.q_pixel_size_mrad,
            'q_calibration_source': result.q_calibration_source,
            'astigmatism_A': list(result.astigmatism),
            'spherical_C3_A': result.spherical_C3,
            'timestamp': datetime.now().isoformat()
        }
        
        json_path = output_dir / 'result.json'
        with open(json_path, 'w') as f:
            json.dump(results_dict, f, indent=2, default=str)
        print(f"  Saved: {json_path}")
        
        # Write standardized validation report
        val_report_path = output_dir / 'validation_report.json'
        write_validation_report(result, val_report_path, hp_file)
        print(f"  Saved: {val_report_path}")
        
        # Generate diagnostics
        if args.diagnostics:
            generate_diagnostics(
                dataset,
                result,
                output_dir,
                prefix="single",
                include_supervisor_outputs=True,
            )
    
    print(f"\n{'='*70}")
    print(f"RESULT: dF = {result.defocus_nm:.1f} nm")
    print(f"{'='*70}")


# =============================================================================
# BATCH PROCESSING
# =============================================================================

def run_batch(args) -> None:
    """Process multiple files in batch."""
    print(f"\n{'='*70}")
    print("BATCH DEFOCUS PROCESSING")
    print(f"{'='*70}")
    
    data_root = Path(args.data_root)
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all .hp files
    hp_files = list(data_root.rglob("*.hp"))
    
    if len(hp_files) == 0:
        print(f"ERROR: No .hp files found in {data_root}")
        sys.exit(1)
    
    print(f"Found {len(hp_files)} .hp files")
    
    # Default currents
    currents = {}
    if args.currents_json:
        with open(args.currents_json) as f:
            currents = json.load(f)
    else:
        currents = {'focus': 11.0440, 'under': 11.0340, 'over': 11.0540}
    
    # Process each file
    results = []
    
    for i, hp_file in enumerate(hp_files):
        print(f"\n[{i+1}/{len(hp_files)}] {hp_file.name}")
        
        # Infer focus state from path/name
        focus_state = 'unknown'
        path_lower = str(hp_file).lower()
        if 'focus' in path_lower and 'under' not in path_lower and 'over' not in path_lower:
            focus_state = 'focus'
        elif 'under' in path_lower:
            focus_state = 'under'
        elif 'over' in path_lower:
            focus_state = 'over'
        
        # Infer tilt from parent directory
        tilt_id = hp_file.parent.parent.name if 'tilt' in hp_file.parent.parent.name.lower() else hp_file.parent.name
        
        try:
            # Infer expected sign (optional prior)
            expected_sign = None
            if args.enforce_sign_prior:
                if focus_state == 'over':
                    expected_sign = 1
                elif focus_state == 'under':
                    expected_sign = -1
                
            result = estimate_defocus_from_hp(
                hp_file,
                alpha_mrad=args.alpha,
                energy_keV=args.energy,
                subtract_background=args.background,
                background_center_px=tuple(args.bg_center) if args.bg_center else None,
                background_radii_px=tuple(args.bg_radii) if args.bg_radii else None,
                use_rings=args.calibrate_ring,
                ring_material=args.ring_material,
                ring_hkl=args.ring_hkl,
                physics_mode=args.physics_mode,
                expected_defocus_sign=expected_sign,
                enforce_sign_prior=args.enforce_sign_prior,
                device='gpu' if args.gpu else 'cpu',
                verbose=False
            )
            
            results.append({
                'file': hp_file.name,
                'path': str(hp_file),
                'tilt_id': tilt_id,
                'focus_state': focus_state,
                'current': currents.get(focus_state, np.nan),
                'defocus_nm': result.defocus_nm,
                'C1_angstrom': result.C1_angstrom,
                'rotation_deg': result.rotation_deg,
                'q_pixel_size_mrad': result.q_pixel_size_mrad,
                'q_calibration_source': result.q_calibration_source,
                'success': result.success,
                'error': result.error_message if not result.success else ''
            })
            
            if result.success:
                print(f"  ✓ dF = {result.defocus_nm:.1f} nm")
            else:
                print(f"  ✗ {result.error_message}")
        
        except Exception as e:
            print(f"  ✗ ERROR: {e}")
            results.append({
                'file': hp_file.name,
                'path': str(hp_file),
                'tilt_id': tilt_id,
                'focus_state': focus_state,
                'current': currents.get(focus_state, np.nan),
                'defocus_nm': np.nan,
                'C1_angstrom': np.nan,
                'rotation_deg': np.nan,
                'q_pixel_size_mrad': np.nan,
                'q_calibration_source': '',
                'success': False,
                'error': str(e)
            })
    
    # Save results
    df = pd.DataFrame(results)

    # Independent cross-check: defocus vs objective current slope by tilt
    # Expected convention: increasing objective current -> increasing overfocus -> dF increases.
    df['current_defocus_slope_nm_per_unit'] = np.nan
    df['current_sign_check_pass'] = np.nan
    for tilt_id, g in df.groupby('tilt_id'):
        m = np.isfinite(g['current'].to_numpy(dtype=float)) & np.isfinite(g['defocus_nm'].to_numpy(dtype=float))
        if np.sum(m) >= 2:
            x = g.loc[m, 'current'].to_numpy(dtype=float)
            y = g.loc[m, 'defocus_nm'].to_numpy(dtype=float)
            slope = float(np.polyfit(x, y, 1)[0])
            passed = bool(slope > 0)
            df.loc[g.index, 'current_defocus_slope_nm_per_unit'] = slope
            df.loc[g.index, 'current_sign_check_pass'] = passed

    csv_path = output_dir / 'defocus_results.csv'
    df.to_csv(csv_path, index=False)
    print(f"\nSaved results: {csv_path}")
    
    # Summary
    success_count = df['success'].sum()
    print(f"\n{'='*70}")
    print(f"BATCH COMPLETE: {success_count}/{len(hp_files)} successful")
    
    if success_count > 0:
        df_success = df[df['success']]
        print(f"Defocus range: [{df_success['defocus_nm'].min():.1f}, {df_success['defocus_nm'].max():.1f}] nm")
        print(f"Defocus mean:  {df_success['defocus_nm'].mean():.1f} ± {df_success['defocus_nm'].std():.1f} nm")

    if 'current_sign_check_pass' in df.columns:
        checks = df[['tilt_id', 'current_defocus_slope_nm_per_unit', 'current_sign_check_pass']].drop_duplicates()
        checks = checks[np.isfinite(checks['current_defocus_slope_nm_per_unit'])]
        if len(checks):
            n_ok = int(np.sum(checks['current_sign_check_pass'].astype(bool)))
            print(f"Current-sign cross-check: {n_ok}/{len(checks)} tilt groups pass")
            for _, row in checks.iterrows():
                status = "PASS" if bool(row['current_sign_check_pass']) else "FAIL"
                print(f"  - {row['tilt_id']}: slope={row['current_defocus_slope_nm_per_unit']:.1f} nm/unit ({status})")

    print(f"{'='*70}")


# =============================================================================
# DIAGNOSTICS ONLY
# =============================================================================

def run_diagnose(args) -> None:
    """Generate diagnostics for a single file."""
    print(f"\n{'='*70}")
    print("DIAGNOSTIC MODE")
    print(f"{'='*70}")
    
    hp_file = Path(args.hp_file)
    output_dir = Path(args.out) if args.out else hp_file.parent / "diagnostics"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    dataset = EnhancedHPLoader.load(
        hp_file,
        alpha_mrad=args.alpha,
        subtract_background=args.background,
        background_center_px=tuple(args.bg_center) if args.bg_center else None,
        background_radii_px=tuple(args.bg_radii) if args.bg_radii else None,
        verbose=True
    )
    
    # Run parallax (minimal)
    engine = EnhancedParallax(
        dataset=dataset,
        energy_keV=args.energy,
        alpha_mrad=args.alpha,
        use_rings=args.calibrate_ring,
        ring_material=args.ring_material,
        ring_hkl=args.ring_hkl,
        physics_mode=args.physics_mode,
        verbose=True
    )
    
    result = engine.estimate_defocus(
        device='cpu',
        enforce_sign_prior=args.enforce_sign_prior,
    )
    
    # Generate all diagnostics
    generate_diagnostics(
        dataset,
        result,
        output_dir,
        prefix="diag",
        include_supervisor_outputs=True,
    )
    
    print(f"\n{'='*70}")
    print(f"Diagnostics saved to: {output_dir}")
    print(f"{'='*70}")


# =============================================================================
# MAIN CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Enhanced Parallax Defocus Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single file analysis
  python run_defocus_pipeline.py single --hp_file scan.hp --alpha 20 --diagnostics
  
  # Batch processing
  python run_defocus_pipeline.py batch --data_root ./data --alpha 20 --out results/
  
  # Generate diagnostics only
  python run_defocus_pipeline.py diagnose --hp_file scan.hp --alpha 20
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # ---------- Single file ----------
    single_parser = subparsers.add_parser('single', help='Process single .hp file')
    single_parser.add_argument('--hp_file', type=str, required=True, help='Path to .hp file')
    single_parser.add_argument('--alpha', type=float, required=True, help='Convergence angle (mrad)')
    single_parser.add_argument('--energy', type=float, default=200.0, help='Beam energy (keV)')
    single_parser.add_argument('--out', type=str, default=None, help='Output directory')
    single_parser.add_argument('--background', action='store_true', help='Subtract background')
    single_parser.add_argument('--gpu', action='store_true', help='Use GPU')
    single_parser.add_argument('--max_order', type=int, default=4, help='Max aberration order')
    single_parser.add_argument('--diagnostics', action='store_true', help='Generate diagnostic plots')
    single_parser.add_argument('--calibrate_ring', action='store_true', help='Use ring-based Q calibration')
    single_parser.add_argument('--ring_material', type=str, default='Au', help='Ring material (Au, Al, C_amorphous)')
    single_parser.add_argument('--ring_hkl', type=str, default='111', help='Ring reflection label (e.g. 111, 220)')
    single_parser.add_argument('--physics_mode', type=str, default='enhanced_auto', choices=['enhanced_auto', 'supervisor_strict'], help='Physics behavior preset')
    single_parser.add_argument('--enforce_sign_prior', action='store_true', help='Flag sign conflicts (no auto-flip)')
    single_parser.add_argument('--bg_center', type=float, nargs=2, default=None, metavar=('CY', 'CX'), help='Manual ADF center in detector pixels')
    single_parser.add_argument('--bg_radii', type=float, nargs=2, default=None, metavar=('R_INNER', 'R_OUTER'), help='Manual ADF annulus radii in pixels')
    
    # ---------- Batch ----------
    batch_parser = subparsers.add_parser('batch', help='Batch process directory')
    batch_parser.add_argument('--data_root', type=str, required=True, help='Root data directory')
    batch_parser.add_argument('--alpha', type=float, required=True, help='Convergence angle (mrad)')
    batch_parser.add_argument('--energy', type=float, default=200.0, help='Beam energy (keV)')
    batch_parser.add_argument('--out', type=str, required=True, help='Output directory')
    batch_parser.add_argument('--background', action='store_true', help='Subtract background')
    batch_parser.add_argument('--gpu', action='store_true', help='Use GPU')
    batch_parser.add_argument('--currents_json', type=str, default=None, help='JSON with focus state currents')
    batch_parser.add_argument('--calibrate_ring', action='store_true', help='Use ring-based Q calibration')
    batch_parser.add_argument('--ring_material', type=str, default='Au', help='Ring material (Au, Al, C_amorphous)')
    batch_parser.add_argument('--ring_hkl', type=str, default='111', help='Ring reflection label (e.g. 111, 220)')
    batch_parser.add_argument('--physics_mode', type=str, default='enhanced_auto', choices=['enhanced_auto', 'supervisor_strict'], help='Physics behavior preset')
    batch_parser.add_argument('--enforce_sign_prior', action='store_true', help='Flag sign conflicts (no auto-flip)')
    batch_parser.add_argument('--bg_center', type=float, nargs=2, default=None, metavar=('CY', 'CX'), help='Manual ADF center in detector pixels')
    batch_parser.add_argument('--bg_radii', type=float, nargs=2, default=None, metavar=('R_INNER', 'R_OUTER'), help='Manual ADF annulus radii in pixels')
    
    # ---------- Diagnose ----------
    diag_parser = subparsers.add_parser('diagnose', help='Generate diagnostics only')
    diag_parser.add_argument('--hp_file', type=str, required=True, help='Path to .hp file')
    diag_parser.add_argument('--alpha', type=float, required=True, help='Convergence angle (mrad)')
    diag_parser.add_argument('--energy', type=float, default=200.0, help='Beam energy (keV)')
    diag_parser.add_argument('--out', type=str, default=None, help='Output directory')
    diag_parser.add_argument('--background', action='store_true', help='Subtract background')
    diag_parser.add_argument('--calibrate_ring', action='store_true', help='Use ring-based Q calibration')
    diag_parser.add_argument('--ring_material', type=str, default='Au', help='Ring material (Au, Al, C_amorphous)')
    diag_parser.add_argument('--ring_hkl', type=str, default='111', help='Ring reflection label (e.g. 111, 220)')
    diag_parser.add_argument('--physics_mode', type=str, default='enhanced_auto', choices=['enhanced_auto', 'supervisor_strict'], help='Physics behavior preset')
    diag_parser.add_argument('--enforce_sign_prior', action='store_true', help='Flag sign conflicts (no auto-flip)')
    diag_parser.add_argument('--bg_center', type=float, nargs=2, default=None, metavar=('CY', 'CX'), help='Manual ADF center in detector pixels')
    diag_parser.add_argument('--bg_radii', type=float, nargs=2, default=None, metavar=('R_INNER', 'R_OUTER'), help='Manual ADF annulus radii in pixels')
    
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        sys.exit(0)
    
    if args.command == 'single':
        run_single(args)
    elif args.command == 'batch':
        run_batch(args)
    elif args.command == 'diagnose':
        run_diagnose(args)


if __name__ == '__main__':
    main()
