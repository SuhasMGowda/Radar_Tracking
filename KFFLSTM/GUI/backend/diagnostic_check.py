"""
diagnostic_check.py
-------------------
Verify that normalization/denormalization is working correctly.
Run this after fixing the code to ensure RMSE values are reasonable.

Usage:
    python diagnostic_check.py <model.pt> <measurement.csv> <gt.csv>
"""

import sys
import numpy as np

# Add your project path if needed
# sys.path.insert(0, '/path/to/your/kfflstm/src')

from model_backend import run_kfflstm_inference
from radar_io import load_spherical_csv


def check_data_scales(measurement_csv: str, gt_csv: str):
    """Check the scale/range of input data."""
    print("\n" + "="*60)
    print("DATA SCALE CHECK")
    print("="*60)
    
    meas_seq = load_spherical_csv(measurement_csv)
    gt_seq = load_spherical_csv(gt_csv)
    
    print("\nMeasurement Cartesian:")
    print(f"  X: [{meas_seq.cartesian[:, 0].min():.2f}, {meas_seq.cartesian[:, 0].max():.2f}], "
          f"mean={meas_seq.cartesian[:, 0].mean():.2f}, std={meas_seq.cartesian[:, 0].std():.2f}")
    print(f"  Y: [{meas_seq.cartesian[:, 1].min():.2f}, {meas_seq.cartesian[:, 1].max():.2f}], "
          f"mean={meas_seq.cartesian[:, 1].mean():.2f}, std={meas_seq.cartesian[:, 1].std():.2f}")
    print(f"  Z: [{meas_seq.cartesian[:, 2].min():.2f}, {meas_seq.cartesian[:, 2].max():.2f}], "
          f"mean={meas_seq.cartesian[:, 2].mean():.2f}, std={meas_seq.cartesian[:, 2].std():.2f}")
    
    print("\nGround Truth Cartesian:")
    print(f"  X: [{gt_seq.cartesian[:, 0].min():.2f}, {gt_seq.cartesian[:, 0].max():.2f}], "
          f"mean={gt_seq.cartesian[:, 0].mean():.2f}, std={gt_seq.cartesian[:, 0].std():.2f}")
    print(f"  Y: [{gt_seq.cartesian[:, 1].min():.2f}, {gt_seq.cartesian[:, 1].max():.2f}], "
          f"mean={gt_seq.cartesian[:, 1].mean():.2f}, std={gt_seq.cartesian[:, 1].std():.2f}")
    print(f"  Z: [{gt_seq.cartesian[:, 2].min():.2f}, {gt_seq.cartesian[:, 2].max():.2f}], "
          f"mean={gt_seq.cartesian[:, 2].mean():.2f}, std={gt_seq.cartesian[:, 2].std():.2f}")
    
    print("\nMeasurement Spherical:")
    print(f"  Range:     [{meas_seq.spherical[:, 0].min():.2f}, {meas_seq.spherical[:, 0].max():.2f}]")
    print(f"  Azimuth:   [{meas_seq.spherical[:, 1].min():.2f}, {meas_seq.spherical[:, 1].max():.2f}]")
    print(f"  Elevation: [{meas_seq.spherical[:, 2].min():.2f}, {meas_seq.spherical[:, 2].max():.2f}]")


def check_inference_output(model_pt: str, measurement_csv: str, gt_csv: str):
    """Run inference and check output scales."""
    print("\n" + "="*60)
    print("INFERENCE OUTPUT CHECK")
    print("="*60)
    
    result = run_kfflstm_inference(model_pt, measurement_csv, gt_csv)
    
    print("\nEstimate Cartesian (after denormalization):")
    print(f"  X: [{result.est_cart[:, 0].min():.2f}, {result.est_cart[:, 0].max():.2f}], "
          f"mean={result.est_cart[:, 0].mean():.2f}, std={result.est_cart[:, 0].std():.2f}")
    print(f"  Y: [{result.est_cart[:, 1].min():.2f}, {result.est_cart[:, 1].max():.2f}], "
          f"mean={result.est_cart[:, 1].mean():.2f}, std={result.est_cart[:, 1].std():.2f}")
    print(f"  Z: [{result.est_cart[:, 2].min():.2f}, {result.est_cart[:, 2].max():.2f}], "
          f"mean={result.est_cart[:, 2].mean():.2f}, std={result.est_cart[:, 2].std():.2f}")
    
    print("\nGround Truth Cartesian (for comparison):")
    print(f"  X: [{result.gt_cart[:, 0].min():.2f}, {result.gt_cart[:, 0].max():.2f}], "
          f"mean={result.gt_cart[:, 0].mean():.2f}, std={result.gt_cart[:, 0].std():.2f}")
    print(f"  Y: [{result.gt_cart[:, 1].min():.2f}, {result.gt_cart[:, 1].max():.2f}], "
          f"mean={result.gt_cart[:, 1].mean():.2f}, std={result.gt_cart[:, 1].std():.2f}")
    print(f"  Z: [{result.gt_cart[:, 2].min():.2f}, {result.gt_cart[:, 2].max():.2f}], "
          f"mean={result.gt_cart[:, 2].mean():.2f}, std={result.gt_cart[:, 2].std():.2f}")
    
    # Check if scales match (they should be in the same ballpark)
    est_scale = np.mean(np.abs(result.est_cart))
    gt_scale = np.mean(np.abs(result.gt_cart))
    scale_ratio = est_scale / (gt_scale + 1e-10)
    
    print(f"\nScale Check:")
    print(f"  Estimate mean abs value: {est_scale:.2f}")
    print(f"  GT mean abs value:       {gt_scale:.2f}")
    print(f"  Ratio (should be ~1.0):  {scale_ratio:.3f}")
    
    if scale_ratio < 0.5 or scale_ratio > 2.0:
        print("  ⚠️  WARNING: Scale mismatch detected! Estimate and GT are in different scales.")
    else:
        print("  ✓ Scales match - normalization/denormalization is working correctly")
    
    print("\n" + "="*60)
    print("METRICS")
    print("="*60)
    if result.metrics:
        for key, value in result.metrics.items():
            print(f"  {key:20s}: {value:8.4f}")
    
    print(f"\nInference time: {result.elapsed_s:.3f} seconds")
    
    # Final verdict
    print("\n" + "="*60)
    if result.metrics and result.metrics['Overall_RMSE'] < 50:
        print("✓ RMSE looks reasonable (< 50 units)")
        if result.metrics['Overall_RMSE'] < 5:
            print("✓✓ RMSE is excellent (< 5 units)")
    elif result.metrics and result.metrics['Overall_RMSE'] > 100:
        print("✗ RMSE is very high (> 100) - likely still a scaling issue")
    print("="*60)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)
    
    model_pt = sys.argv[1]
    measurement_csv = sys.argv[2]
    gt_csv = sys.argv[3]
    
    try:
        check_data_scales(measurement_csv, gt_csv)
        check_inference_output(model_pt, measurement_csv, gt_csv)
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
