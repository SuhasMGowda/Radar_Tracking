"""
Diagnostic script to verify the normalization fix for spherical coordinates.

This script helps verify that the model is using consistent global normalization
statistics during inference, which is critical when switching from Cartesian to
spherical coordinates.

Usage:
    python verify_normalization_fix.py <model.pt>
"""

import sys
import numpy as np
import torch

def verify_checkpoint_has_norm_stats(model_path: str):
    """Check if checkpoint contains normalization statistics."""
    print("\n" + "="*70)
    print("CHECKPOINT VERIFICATION")
    print("="*70)
    
    try:
        ckpt = torch.load(model_path, map_location="cpu")
    except Exception as e:
        print(f"❌ Failed to load checkpoint: {e}")
        return False
    
    # Check for required fields
    required_fields = ["model_state_dict", "config"]
    for field in required_fields:
        if field not in ckpt:
            print(f"❌ Missing '{field}' in checkpoint")
            return False
        print(f"✓ Found '{field}'")
    
    # Check for normalization statistics
    if "norm_stats" not in ckpt:
        print("❌ Missing 'norm_stats' in checkpoint")
        print("   → Model was trained with OLD code that doesn't save normalization stats")
        print("   → You MUST retrain the model with the updated train.py")
        return False
    
    norm_stats = ckpt["norm_stats"]
    print(f"✓ Found 'norm_stats' with {len(norm_stats)} training sequences")
    
    if not norm_stats:
        print("❌ norm_stats is empty!")
        return False
    
    # Compute and display global statistics
    print("\n" + "-"*70)
    print("GLOBAL NORMALIZATION STATISTICS")
    print("-"*70)
    
    means = np.array([m for m, s in norm_stats])
    stds = np.array([s for m, s in norm_stats])
    
    global_mean = means.mean(axis=0)
    global_std_components = stds ** 2
    sq_diffs = (means - global_mean) ** 2
    global_variance = global_std_components.mean(axis=0) + sq_diffs.mean(axis=0)
    global_std = np.sqrt(global_variance)
    
    print(f"\nComputed from {len(norm_stats)} training sequences:")
    print(f"\n  Global Mean: [{global_mean[0]:8.2f}, {global_mean[1]:8.2f}, {global_mean[2]:8.2f}]")
    print(f"  Global Std:  [{global_std[0]:8.2f}, {global_std[1]:8.2f}, {global_std[2]:8.2f}]")
    
    # Analyze per-sequence statistics
    print(f"\n  Per-sequence statistics (for context):")
    print(f"    Means - Min: {means.min(axis=0)}, Max: {means.max(axis=0)}")
    print(f"    Stds  - Min: {stds.min(axis=0)}, Max: {stds.max(axis=0)}")
    
    # Check for scale balance (important for spherical coords!)
    std_ratio = global_std.max() / (global_std.min() + 1e-10)
    print(f"\n  Scale ratio (max_std / min_std): {std_ratio:.2f}")
    
    if std_ratio > 10:
        print("  ⚠️  WARNING: Large scale imbalance detected!")
        print("      This indicates dimensions with very different ranges.")
        print("      For spherical coords: range (km) vs azimuth/elevation (radians)")
        print("      → Make sure this is expected for your data type")
    else:
        print("  ✓ Reasonable scale balance")
    
    return True


def analyze_data_scales(measurement_csv: str, spherical: bool = False):
    """Analyze the scales in your measurement data."""
    print("\n" + "="*70)
    print("MEASUREMENT DATA SCALE ANALYSIS")
    print("="*70)
    
    try:
        from radar_io import load_spherical_csv
        seq = load_spherical_csv(measurement_csv)
        
        if spherical:
            data = seq.spherical
            labels = ["Range (km)", "Azimuth (rad)", "Elevation (rad)"]
        else:
            data = seq.cartesian
            labels = ["X (km)", "Y (km)", "Z (km)"]
        
        print(f"\nData from: {measurement_csv}")
        print(f"Sequence length: {len(data)} samples\n")
        
        for i, label in enumerate(labels):
            d = data[:, i]
            print(f"{label:20} | min: {d.min():8.2f}  max: {d.max():8.2f}  "
                  f"mean: {d.mean():8.2f}  std: {d.std():8.2f}")
        
        # Show what normalized values would look like
        if spherical:
            print("\n" + "-"*70)
            print("EXAMPLE: Per-sequence normalization (OLD - causes RMSE spike)")
            print("-"*70)
            seq_mean = data.mean(axis=0)
            seq_std = data.std(axis=0)
            data_norm = (data - seq_mean) / seq_std
            print("\nNormalized values (first sample of each dimension):")
            for i, label in enumerate(labels):
                print(f"  {label:20} | {data_norm[0, i]:8.4f}")
            print("\nThis shows the HUGE scale imbalance:")
            print("  - Range is large, azimuth/elevation are small")
            print("  - Kalman filter gets confused → RMSE spikes")
        
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        print("   Make sure radar_io.py is in the path")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python verify_normalization_fix.py <model.pt> [measurement.csv]")
        print("\nExample:")
        print("  python verify_normalization_fix.py Results/checkpoints/best_model.pt")
        sys.exit(1)
    
    model_path = sys.argv[1]
    
    # Verify checkpoint
    success = verify_checkpoint_has_norm_stats(model_path)
    
    # Optionally analyze measurement data
    if len(sys.argv) > 2:
        meas_path = sys.argv[2]
        analyze_data_scales(meas_path, spherical=True)
    
    print("\n" + "="*70)
    if success:
        print("✓ CHECKPOINT IS VALID - Ready to use with updated inference code")
    else:
        print("❌ CHECKPOINT NEEDS RETRAINING - See instructions above")
    print("="*70 + "\n")
