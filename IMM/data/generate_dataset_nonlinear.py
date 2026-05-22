import numpy as np
import pandas as pd
import os

np.random.seed(42)

# ==============================
# 🔹 CONFIG
# ==============================
N_POINTS = 200
DT = 1.0

# Radar noise
R_STD = 20
AZM_STD = np.deg2rad(0.5)
ELV_STD = np.deg2rad(0.2)

# ==============================
# 🔹 CONVERSION
# ==============================
def cartesian_to_spherical(x, y, z):
    r = np.sqrt(x**2 + y**2 + z**2)
    r_safe = np.where(r == 0, 1e-6, r)

    az = np.arctan2(y, x)
    el = np.arcsin(np.clip(z / r_safe, -1.0, 1.0))

    return r, az, el


def add_noise(r, az, el):
    r_n = r + np.random.normal(0, R_STD, len(r))
    r_n = np.maximum(r_n, 1e-3)   # prevent negative/zero
    az_n = az + np.random.normal(0, AZM_STD, len(az))
    el_n = el + np.random.normal(0, ELV_STD, len(el))
    return r_n, az_n, el_n


# ==============================
# 🔹 NONLINEAR TRAJECTORIES
# ==============================

def circular_motion(t):
    R = 1000
    omega = 0.05

    x = R * np.cos(omega * t)
    y = R * np.sin(omega * t)
    z = 100 + 2 * t

    return x, y, z


def spiral_motion(t):
    R = 10 * t
    omega = 0.1

    x = R * np.cos(omega * t)
    y = R * np.sin(omega * t)
    z = 50 + t

    return x, y, z


def sinusoidal_motion(t):
    x = 100 * t
    y = 500 * np.sin(0.05 * t)
    z = 200 * np.cos(0.03 * t)

    return x, y, z


def accelerating_curve(t):
    x = t**2
    y = 0.5 * t**2
    z = 2 * t

    return x, y, z


def mixed_motion(t):
    x = np.zeros_like(t, dtype=float)
    y = np.zeros_like(t, dtype=float)
    z = np.zeros_like(t, dtype=float)

    for i in range(len(t)):

        # -------- Phase 1: Linear --------
        if i < 70:
            x[i] = 50 * i
            y[i] = 20 * i
            z[i] = 5 * i

        # -------- Phase 2: Smooth transition to circular --------
        elif i < 140:
            alpha = (i - 70) / 70  # 0 → 1

            # Linear continuation
            x_lin = 50 * i
            y_lin = 20 * i
            z_lin = 5 * i

            # Circular motion
            R = 2000
            x_circ = R * np.cos(0.05 * i)
            y_circ = R * np.sin(0.05 * i)
            z_circ = 300 + i

            #  Smooth blend
            x[i] = (1 - alpha) * x_lin + alpha * x_circ
            y[i] = (1 - alpha) * y_lin + alpha * y_circ
            z[i] = (1 - alpha) * z_lin + alpha * z_circ

        # -------- Phase 3: Smooth transition to acceleration --------
        else:
            alpha = (i - 140) / 60  # 0 → 1

            # Circular continuation
            R = 2000
            x_circ = R * np.cos(0.05 * i)
            y_circ = R * np.sin(0.05 * i)
            z_circ = 300 + i

            # Acceleration
            x_acc = i**2
            y_acc = 0.3 * i**2
            z_acc = 10 * i

            #  Smooth blend
            x[i] = (1 - alpha) * x_circ + alpha * x_acc
            y[i] = (1 - alpha) * y_circ + alpha * y_acc
            z[i] = (1 - alpha) * z_circ + alpha * z_acc

    return x, y, z


# ==============================
# 🔹 MAIN GENERATOR
# ==============================
def generate_dataset(name, trajectory_fn):

    t = np.arange(N_POINTS)

    # Cartesian GT
    x, y, z = trajectory_fn(t)

    # Convert to spherical
    r_gt, az_gt, el_gt = cartesian_to_spherical(x, y, z)

    # Add noise → measurements
    r_m, az_m, el_m = add_noise(r_gt, az_gt, el_gt)

    # DataFrames
    df_gt = pd.DataFrame({
        "time": t,
        "range": r_gt,
        "azimuth": az_gt,
        "elevation": el_gt
    })

    df_meas = pd.DataFrame({
        "time": t,
        "range": r_m,
        "azimuth": az_m,
        "elevation": el_m
    })

    # Save
    base_path = f"data/datasets/nonlinear/{name}"
    os.makedirs(base_path, exist_ok=True)

    df_gt.to_csv(f"{base_path}/ground_truth.csv", index=False)
    df_meas.to_csv(f"{base_path}/measurements.csv", index=False)

    print(f"{name} dataset generated.")


# ==============================
# 🔹 RUN ALL
# ==============================
if __name__ == "__main__":

    generate_dataset("circular", circular_motion)
    generate_dataset("spiral", spiral_motion)
    generate_dataset("sinusoidal", sinusoidal_motion)
    generate_dataset("acceleration", accelerating_curve)
    generate_dataset("mixed", mixed_motion)

    print("All nonlinear datasets generated!")