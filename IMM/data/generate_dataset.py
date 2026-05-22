from pathlib import Path

import numpy as np
import pandas as pd

# Configuration
DT = 1.0
N_POINTS = 200
R_STD = 20.0
AZ_STD = np.deg2rad(0.5)  # radians
EL_STD = np.deg2rad(0.2)  # radians
R_EPS = 1e-6

BASE_OUTPUT_DIR = Path("data/datasets/linear")

DATASET_CONFIGS = [
    {"name": "dataset_1", "x0": 0.0, "y0": 0.0, "z0": 0.0, "vx": 100.0, "vy": 50.0, "vz": 20.0},
    {"name": "dataset_2", "x0": 0.0, "y0": 0.0, "z0": 0.0, "vx": 200.0, "vy": 20.0, "vz": 10.0},
    {"name": "dataset_3", "x0": 0.0, "y0": 0.0, "z0": 0.0, "vx": 50.0, "vy": 100.0, "vz": 80.0},
    {"name": "dataset_4", "x0": 0.0, "y0": 0.0, "z0": 0.0, "vx": -100.0, "vy": 40.0, "vz": 20.0},
    {"name": "dataset_5", "x0": 1.0, "y0": 1.0, "z0": 1.0, "vx": 100.0, "vy": 50.0, "vz": 20.0},
    {"name": "dataset_6", "x0": 10000.0, "y0": 5000.0, "z0": 2000.0, "vx": 300.0, "vy": 100.0, "vz": 50.0},
]


def generate_linear_trajectory(x0, y0, z0, vx, vy, vz, n_points=N_POINTS, dt=DT):
    t = np.arange(n_points, dtype=float) * dt
    x = x0 + vx * t
    y = y0 + vy * t
    z = z0 + vz * t
    return t, x, y, z


def cartesian_to_spherical(x, y, z):
    r = np.sqrt(x**2 + y**2 + z**2)
    r_safe = np.maximum(r, R_EPS)
    az = np.arctan2(y, x)
    el = np.arcsin(np.clip(z / r_safe, -1.0, 1.0))
    return r, az, el


def add_spherical_noise(r, az, el, rng):
    r_noisy = r + rng.normal(0.0, R_STD, size=r.shape)
    az_noisy = az + rng.normal(0.0, AZ_STD, size=az.shape)
    el_noisy = el + rng.normal(0.0, EL_STD, size=el.shape)
    return r_noisy, az_noisy, el_noisy


def _save_dataset(dataset_dir, t, r_gt, az_gt, el_gt, r_m, az_m, el_m):
    gt_path = dataset_dir / "ground_truth.csv"
    meas_path = dataset_dir / "measurements.csv"

    gt_df = pd.DataFrame(
        {
            "time": t,
            "range": r_gt,
            "azimuth": az_gt,
            "elevation": el_gt,
        }
    )

    meas_df = pd.DataFrame(
        {
            "time": t,
            "range": r_m,
            "azimuth": az_m,
            "elevation": el_m,
        }
    )

    gt_df.to_csv(gt_path, index=False)
    meas_df.to_csv(meas_path, index=False)
    return gt_path, meas_path


def generate_all_datasets(seed=42):
    rng = np.random.default_rng(seed)
    BASE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    created_files = []
    for cfg in DATASET_CONFIGS:
        dataset_dir = BASE_OUTPUT_DIR / cfg["name"]
        dataset_dir.mkdir(parents=True, exist_ok=True)

        t, x, y, z = generate_linear_trajectory(
            x0=cfg["x0"],
            y0=cfg["y0"],
            z0=cfg["z0"],
            vx=cfg["vx"],
            vy=cfg["vy"],
            vz=cfg["vz"],
        )

        r_gt, az_gt, el_gt = cartesian_to_spherical(x, y, z)
        r_m, az_m, el_m = add_spherical_noise(r_gt, az_gt, el_gt, rng)

        gt_path, meas_path = _save_dataset(dataset_dir, t, r_gt, az_gt, el_gt, r_m, az_m, el_m)
        created_files.extend([gt_path, meas_path])

    print("Dataset generation completed.")
    print(f"Output root: {BASE_OUTPUT_DIR.as_posix()}")
    print("Created files:")
    for file_path in created_files:
        print(f" - {file_path.as_posix()}")


if __name__ == "__main__":
    generate_all_datasets()