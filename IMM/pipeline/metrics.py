import numpy as np
def _validate_spherical(estimates_sph, ground_truth_sph):
    estimates_sph = np.asarray(estimates_sph, dtype=float)
    ground_truth_sph = np.asarray(ground_truth_sph, dtype=float)

    if estimates_sph.shape != ground_truth_sph.shape:
        raise ValueError("Shape mismatch between estimates and ground truth")
    if estimates_sph.ndim != 2 or estimates_sph.shape[1] != 3:
        raise ValueError(
            "Inputs must be spherical coordinates with shape (N, 3)."
        )

    return estimates_sph, ground_truth_sph


def _wrap_angle(angle_diff):
    return np.arctan2(np.sin(angle_diff), np.cos(angle_diff))


def compute_rmse(estimates_sph, ground_truth_sph):
    estimates_sph, ground_truth_sph = _validate_spherical(estimates_sph, ground_truth_sph)

    # Keep only rows where both estimate and ground truth are finite.
    valid_rows = np.isfinite(estimates_sph).all(axis=1) & np.isfinite(ground_truth_sph).all(axis=1)
    estimates_sph = estimates_sph[valid_rows]
    ground_truth_sph = ground_truth_sph[valid_rows]
    if estimates_sph.shape[0] == 0:
        return {
            "overall_rmse": None,
            "rmse_range": None,
            "rmse_az": None,
            "rmse_el": None,
            "estimates_spherical": estimates_sph,
            "ground_truth_spherical": ground_truth_sph,
        }

    diff = estimates_sph - ground_truth_sph
    diff[:, 1] = _wrap_angle(diff[:, 1])  # azimuth wrap in radians

    overall_rmse = np.sqrt(np.mean(np.sum(diff**2, axis=1)))
    rmse_range = np.sqrt(np.mean(diff[:, 0] ** 2))
    rmse_az = np.sqrt(np.mean(diff[:, 1] ** 2))
    rmse_el = np.sqrt(np.mean(diff[:, 2] ** 2))

    return {
        "overall_rmse": overall_rmse,
        "rmse_range": rmse_range,
        "rmse_az": rmse_az,
        "rmse_el": rmse_el,
        "estimates_spherical": estimates_sph,
        "ground_truth_spherical": ground_truth_sph,
    }

# Backward-compatible alias for existing callers.
compute_full_rmse = compute_rmse