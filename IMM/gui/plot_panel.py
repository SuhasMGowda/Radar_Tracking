import numpy as np


def _finite_pair(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = min(len(x), len(y))
    x = x[:n]
    y = y[:n]
    if n == 0:
        return x, y
    mask = np.isfinite(x) & np.isfinite(y)
    return x[mask], y[mask]


def _theta_from_azimuth(azimuth):
    azimuth = np.asarray(azimuth, dtype=float)
    if azimuth.size == 0:
        return azimuth
    if np.nanmax(np.abs(azimuth)) > (2 * np.pi + 1e-6):
        return np.deg2rad(azimuth)
    return azimuth


def plot_ppi(ax, r_gt, az_gt, r_m, az_m, r_f, az_f, r_p=None, az_p=None):
    ax.clear()

    # Radar convention: 0° at top (North), angles increase clockwise
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_title("PPI View (Range in meters)")
    ax.grid(True, color="#94a3b8", alpha=0.65, linewidth=0.8)
    ax.tick_params(axis="both", colors="#1f2937", labelsize=9)
    ax.set_rlabel_position(22.5)

    sc = {}

    # =========================
    # Ground Truth (OPTIONAL)
    # =========================
    if r_gt is not None and az_gt is not None:
        az_gt_plot, r_gt_plot = _finite_pair(az_gt, r_gt)
        sc["gt"] = ax.scatter(
            _theta_from_azimuth(az_gt_plot),
            r_gt_plot,
            color="darkgreen",
            alpha=1.0,
            s=12,
            label="Ground Truth"
        )
    else:
        sc["gt"] = None

    # =========================
    # Measurements
    # =========================
    az_m_plot, r_m_plot = _finite_pair(az_m, r_m)
    sc["meas"] = ax.scatter(
        _theta_from_azimuth(az_m_plot),
        r_m_plot,
        color="red",
        s=12,
        label="Measurements"
    )

    # =========================
    # Estimates
    # =========================
    az_f_plot, r_f_plot = _finite_pair(az_f, r_f)
    sc["est"] = ax.scatter(
        _theta_from_azimuth(az_f_plot),
        r_f_plot,
        color="blue",
        s=12,
        label="Estimates"
    )

    # =========================
    # Prediction (OPTIONAL)
    # =========================
    if r_p is not None and az_p is not None and len(r_p) > 0:
        az_p_plot, r_p_plot = _finite_pair(az_p, r_p)
        sc["pred"] = ax.scatter(
            _theta_from_azimuth(az_p_plot),
            r_p_plot,
            color="#b58900",
            s=12,
            label="Prediction"
        )
    else:
        sc["pred"] = None

    # =========================
    # Axis scaling
    # =========================
    if r_gt is not None and np.size(r_gt_plot) > 0:
        r_max = float(np.max(r_gt_plot)) * 1.1
    else:
        r_max = float(np.max(r_m_plot)) * 1.1 if np.size(r_m_plot) > 0 else 1.0

    ax.set_ylim(0, r_max)
    ax.text(
        np.deg2rad(25),
        r_max * 0.95,
        "Range (meters)",
        fontsize=9,
        color="#334155"
    )

    ax.legend(loc="upper right")

    return sc


def plot_range_time(ax, t, r_gt, r_m, r_f, r_p=None):
    ax.clear()
    if r_gt is None:
        ax.set_title("Range vs Time (No Ground Truth)")
    else:
        ax.set_title("Range vs Time")

    sc = {}

    # =========================
    # Ground Truth (OPTIONAL)
    # =========================
    if r_gt is not None:
        t_gt, r_gt_plot = _finite_pair(t, r_gt)
        sc["gt"] = ax.scatter(
            t_gt,
            r_gt_plot,
            color="darkgreen",
            alpha=1.0,
            s=12,
            label="Ground Truth"
        )
    else:
        sc["gt"] = None

    # =========================
    # Measurements
    # =========================
    t_m, r_m_plot = _finite_pair(t, r_m)
    sc["meas"] = ax.scatter(t_m, r_m_plot, s=12, color="red", label="Measurements")

    # =========================
    # Estimates
    # =========================
    t_f, r_f_plot = _finite_pair(t, r_f)
    sc["est"] = ax.scatter(t_f, r_f_plot, s=12, color="blue", label="Estimates")

    # =========================
    # Prediction (OPTIONAL)
    # =========================
    if r_p is not None and len(r_p) > 0:
        t_p = np.arange(len(r_p))
        t_p_plot, r_p_plot = _finite_pair(t_p, r_p)
        sc["pred"] = ax.scatter(t_p_plot, r_p_plot, s=12, color="#b58900", label="Prediction")
    else:
        sc["pred"] = None

    # =========================
    # Labels
    # =========================
    ax.set_title("Range vs Time")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Range (m)")
    ax.grid(True)
    ax.legend()

    return sc


def plot_az_time(ax, t, az_gt, az_m, az_f, az_p=None):
    ax.clear()

    # =========================
    # Title (GT-aware)
    # =========================
    if az_gt is None:
        ax.set_title("Azimuth vs Time (No Ground Truth)")
    else:
        ax.set_title("Azimuth vs Time")

    sc = {}

    # =========================
    # Ground Truth (OPTIONAL)
    # =========================
    if az_gt is not None:
        t_gt, az_gt_plot = _finite_pair(t, az_gt)
        sc["gt"] = ax.scatter(
            t_gt,
            az_gt_plot,
            color="darkgreen",
            alpha=1.0,
            s=12,
            label="Ground Truth"
        )
    else:
        sc["gt"] = None

    # =========================
    # Measurements
    # =========================
    t_m, az_m_plot = _finite_pair(t, az_m)
    sc["meas"] = ax.scatter(t_m, az_m_plot, s=12, color="red", label="Measurements")

    # =========================
    # Estimates
    # =========================
    t_f, az_f_plot = _finite_pair(t, az_f)
    sc["est"] = ax.scatter(t_f, az_f_plot, s=12, color="blue", label="Estimates")

    # =========================
    # Prediction (OPTIONAL)
    # =========================
    if az_p is not None and len(az_p) > 0:
        t_p = np.arange(len(az_p))
        t_p_plot, az_p_plot = _finite_pair(t_p, az_p)
        sc["pred"] = ax.scatter(t_p_plot, az_p_plot, s=12, color="#b58900", label="Prediction")
    else:
        sc["pred"] = None

    # =========================
    # Labels
    # =========================
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Azimuth (deg)")
    ax.grid(True)
    ax.legend()

    return sc


def plot_el_time(ax, t, el_gt, el_m, el_f, el_p=None):
    ax.clear()

    # =========================
    # Title (GT-aware)
    # =========================
    if el_gt is None:
        ax.set_title("Elevation vs Time (No Ground Truth)")
    else:
        ax.set_title("Elevation vs Time")

    sc = {}

    # =========================
    # Ground Truth (OPTIONAL)
    # =========================
    if el_gt is not None:
        t_gt, el_gt_plot = _finite_pair(t, el_gt)
        sc["gt"] = ax.scatter(
            t_gt,
            el_gt_plot,
            color="darkgreen",
            alpha=1.0,
            s=12,
            label="Ground Truth"
        )
    else:
        sc["gt"] = None

    # =========================
    # Measurements
    # =========================
    t_m, el_m_plot = _finite_pair(t, el_m)
    sc["meas"] = ax.scatter(t_m, el_m_plot, s=12, color="red", label="Measurements")

    # =========================
    # Estimates
    # =========================
    t_f, el_f_plot = _finite_pair(t, el_f)
    sc["est"] = ax.scatter(t_f, el_f_plot, s=12, color="blue", label="Estimates")

    # =========================
    # Prediction (OPTIONAL)
    # =========================
    if el_p is not None and len(el_p) > 0:
        t_p = np.arange(len(el_p))
        t_p_plot, el_p_plot = _finite_pair(t_p, el_p)
        sc["pred"] = ax.scatter(t_p_plot, el_p_plot, s=12, color="#b58900", label="Prediction")
    else:
        sc["pred"] = None

    # =========================
    # Labels
    # =========================
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Elevation (deg)")
    ax.grid(True)
    ax.legend(loc="upper right")

    return sc


def plot_az_el(ax, az_gt, el_gt, az_m, el_m, az_f, el_f, az_p=None, el_p=None):
    ax.clear()

    # =========================
    # Title (GT-aware)
    # =========================
    if az_gt is None or el_gt is None:
        ax.set_title("Azimuth vs Elevation (No Ground Truth)")
    else:
        ax.set_title("Azimuth vs Elevation")

    sc = {}

    # =========================
    # Ground Truth (OPTIONAL)
    # =========================
    if az_gt is not None and el_gt is not None:
        az_gt_plot, el_gt_plot = _finite_pair(az_gt, el_gt)
        sc["gt"] = ax.scatter(
            az_gt_plot,
            el_gt_plot,
            color="darkgreen",
            alpha=1.0,
            s=12,
            label="Ground Truth"
        )
    else:
        sc["gt"] = None

    # =========================
    # Measurements
    # =========================
    az_m_plot, el_m_plot = _finite_pair(az_m, el_m)
    sc["meas"] = ax.scatter(az_m_plot, el_m_plot, s=12, color="red", label="Measurements")

    # =========================
    # Estimates
    # =========================
    az_f_plot, el_f_plot = _finite_pair(az_f, el_f)
    sc["est"] = ax.scatter(az_f_plot, el_f_plot, s=12, color="blue", label="Estimates")

    # =========================
    # Prediction (SAFE)
    # =========================
    if (
        az_p is not None and el_p is not None
        and len(az_p) > 0 and len(el_p) > 0
        and len(az_p) == len(el_p)
    ):
        az_p_plot, el_p_plot = _finite_pair(az_p, el_p)
        sc["pred"] = ax.scatter(az_p_plot, el_p_plot, s=12, color="#b58900", label="Prediction")
    else:
        sc["pred"] = None

    # =========================
    # Styling
    # =========================
    ax.set_xlabel("Azimuth (deg)")
    ax.set_ylabel("Elevation (deg)")
    ax.grid(True)
    ax.legend(loc="upper right")

    return sc

def plot_innovation_time(ax, t, innovation):
    ax.clear()

    ax.plot(t, innovation, linewidth=1.5)

    ax.set_title("Innovation vs Time")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Innovation (m)")
    ax.grid(True)


def plot_range_predictions_vs_estimates(ax, t, r_gt, r_m, r_f, r_pred):
    """Plot range estimates vs predictions over time"""
    ax.clear()
    
    if r_gt is None:
        ax.set_title("Range: Estimates vs Predictions (No Ground Truth)")
    else:
        ax.set_title("Range: Estimates vs Predictions")

    sc = {}

    # Ground Truth (OPTIONAL)
    if r_gt is not None:
        t_gt, r_gt_plot = _finite_pair(t, r_gt)
        sc["gt"] = ax.scatter(
            t_gt,
            r_gt_plot,
            color="darkgreen",
            alpha=1.0,
            s=12,
            label="Ground Truth"
        )
    else:
        sc["gt"] = None

    # Measurements
    t_m, r_m_plot = _finite_pair(t, r_m)
    sc["meas"] = ax.scatter(t_m, r_m_plot, s=12, color="red", label="Measurements", alpha=0.5)

    # Estimates (updated after measurement)
    t_f, r_f_plot = _finite_pair(t, r_f)
    sc["est"] = ax.plot(t_f, r_f_plot, 'b-', linewidth=2, label="Estimates", alpha=0.8)[0]

    # Predictions (before measurement update)
    if r_pred is not None and len(r_pred) > 0:
        t_pred, r_pred_plot = _finite_pair(t, r_pred)
        sc["pred"] = ax.plot(t_pred, r_pred_plot, color="#b58900", linewidth=2, linestyle='--', 
                            label="Predictions (Predicted)", alpha=0.8)[0]
    else:
        sc["pred"] = None

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Range (m)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    return sc


def plot_velocity_time(ax, t, vx, vy, vz):
    """Plot velocity components over time"""
    ax.clear()
    
    ax.set_title("Velocity Components vs Time")

    sc = {}
    
    t_vx, vx_plot = _finite_pair(t, vx)
    t_vy, vy_plot = _finite_pair(t, vy)
    t_vz, vz_plot = _finite_pair(t, vz)
    
    if len(t_vx) > 0:
        sc["vx"] = ax.plot(t_vx, vx_plot, 'r-', linewidth=2, label="Vx", alpha=0.7)[0]
    else:
        sc["vx"] = None
    
    if len(t_vy) > 0:
        sc["vy"] = ax.plot(t_vy, vy_plot, 'g-', linewidth=2, label="Vy", alpha=0.7)[0]
    else:
        sc["vy"] = None
    
    if len(t_vz) > 0:
        sc["vz"] = ax.plot(t_vz, vz_plot, 'b-', linewidth=2, label="Vz", alpha=0.7)[0]
    else:
        sc["vz"] = None
    
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Velocity (m/s)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    return sc


def plot_speed_vs_time(ax, t, vx, vy, vz):
    """Plot total speed (magnitude of velocity) over time"""
    ax.clear()
    
    ax.set_title("Speed vs Time")
    
    vx = np.asarray(vx, dtype=float)
    vy = np.asarray(vy, dtype=float)
    vz = np.asarray(vz, dtype=float)
    
    speed = np.sqrt(vx**2 + vy**2 + vz**2)
    t_speed, speed_plot = _finite_pair(t, speed)
    
    if len(t_speed) > 0:
        ax.plot(t_speed, speed_plot, 'purple', linewidth=2, label="Speed")
        ax.fill_between(t_speed, speed_plot, alpha=0.3, color='purple')
    
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Speed (m/s)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    return {}


def plot_prediction_error(ax, t, r_est, r_pred):
    """Plot the difference between estimated and predicted range"""
    ax.clear()
    
    ax.set_title("Prediction Error (Estimate - Prediction)")
    
    r_est = np.asarray(r_est, dtype=float)
    r_pred = np.asarray(r_pred, dtype=float)
    
    if len(r_est) > 0 and len(r_pred) > 0:
        error = r_est - r_pred
        t_error, error_plot = _finite_pair(t, error)
        
        if len(t_error) > 0:
            colors = ['green' if e >= 0 else 'red' for e in error_plot]
            ax.bar(t_error, error_plot, color=colors, alpha=0.6, edgecolor='black', linewidth=0.5)
            ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Error (m)")
    ax.grid(True, alpha=0.3)

    return {}