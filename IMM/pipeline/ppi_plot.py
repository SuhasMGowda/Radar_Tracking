import numpy as np
import matplotlib.pyplot as plt

def ppi_coords(r, azm):
    x = r * np.cos(azm)
    y = r * np.sin(azm)
    return x, y

import matplotlib.pyplot as plt
import numpy as np


def plot_ppi(r_gt, azm_gt,
             r_m, azm_m,
             r_f, azm_f,
             r_p, azm_p):

    # Convert degrees → radians
    azm_gt = np.radians(azm_gt)
    azm_m  = np.radians(azm_m)
    azm_f  = np.radians(azm_f)
    azm_p  = np.radians(azm_p)

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection='polar')

    # Clean light theme
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f8fafc")

    # Radar style
    ax.set_theta_zero_location("N")   # 0° at top
    ax.set_theta_direction(-1)        # clockwise

    # Grid styling
    ax.grid(color="#cbd5e1", linestyle="--", linewidth=0.7)

    # Plot data
    ax.scatter(azm_gt, r_gt, s=8, label="GT")
    ax.scatter(azm_m, r_m, s=8, label="Meas")
    ax.plot(azm_f, r_f, linewidth=2, label="Filtered")
    ax.scatter(azm_p[-1], r_p[-1], s=80, label="Prediction")

    ax.set_title("PPI View", fontsize=14, pad=15)
    ax.legend(loc="upper right")

    return fig