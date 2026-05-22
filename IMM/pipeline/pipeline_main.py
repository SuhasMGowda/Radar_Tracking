import pandas as pd
import numpy as np
np.random.seed(42)

from pipeline.conversion import cartesian_to_spherical, spherical_to_cartesian
from codes.three_D.imm_runner_3D import run_imm_3D
from pipeline.metrics import compute_rmse


def _ensure_radian_angles(az, el):
    az = np.asarray(az, dtype=float)
    el = np.asarray(el, dtype=float)
    if az.size == 0 or el.size == 0:
        return az, el
    # If angles are likely in degrees, convert once to radians.
    if np.nanmax(np.abs(az)) > (2 * np.pi + 1e-3):
        az = np.deg2rad(az)
    if np.nanmax(np.abs(el)) > (np.pi / 2 + 1e-3):
        el = np.deg2rad(el)
    return az, el


def _range_scale_check(r_est, r_gt, n=5):
    r_est = np.asarray(r_est, dtype=float)
    r_gt = np.asarray(r_gt, dtype=float)
    valid = np.isfinite(r_est) & np.isfinite(r_gt) & (r_gt > 1e-6)
    if not np.any(valid):
        return {"ok": False, "sample_r_est": [], "sample_r_gt": [], "median_ratio": None}
    ratio = r_est[valid] / r_gt[valid]
    median_ratio = float(np.median(ratio))
    return {
        "ok": 0.5 <= median_ratio <= 1.5,
        "sample_r_est": r_est[:n].tolist(),
        "sample_r_gt": r_gt[:n].tolist(),
        "median_ratio": median_ratio,
    }


def run_pipeline(meas_path=None, gt_path=None, PI=None,
                 num_cv=1, num_ca=1, num_ct=1,
                 q_cv=0.01, q_ca=0.1, q_ct=0.05,
                 meas_noise=(20, 0.5, 0.2),
                 init_weights=None):

    # ----------------------------------------
    # 0. SAFETY CHECK (VERY IMPORTANT)
    # ----------------------------------------
    if (num_cv + num_ca + num_ct) == 0:
        raise ValueError("At least one model must be selected")

    df_meas = pd.read_csv(meas_path)
    # Normalize CSV column names: strip spaces and lowercase for tolerant access
    df_meas.columns = df_meas.columns.str.strip().str.lower()

    r_m = df_meas["range"].values
    azm_m = df_meas["azimuth"].values
    elv_m = df_meas["elevation"].values
    azm_m, elv_m = _ensure_radian_angles(azm_m, elv_m)

    # Measurements are spherical at input, then converted to Cartesian for IMM.
    meas_cart = np.column_stack(spherical_to_cartesian(r_m, azm_m, elv_m))

    if gt_path is not None:
        df_gt = pd.read_csv(gt_path)
        # Normalize CSV column names: strip spaces and lowercase for tolerant access
        df_gt.columns = df_gt.columns.str.strip().str.lower()

        r_gt = df_gt["range"].values
        az_gt = df_gt["azimuth"].values
        el_gt = df_gt["elevation"].values
        az_gt, el_gt = _ensure_radian_angles(az_gt, el_gt)
        gt_spherical = np.column_stack((r_gt, az_gt, el_gt))
        gt_cart = np.column_stack(spherical_to_cartesian(r_gt, az_gt, el_gt))
    else:
        df_gt = None
        gt_spherical = None
        gt_cart = None

    # ----------------------------------------
    # 4. Run IMM for Cartesian estimates and ground truth
    # ----------------------------------------
    (
    _overall_rmse_imm,
    _rmse_x_imm,
    _rmse_y_imm,
    _rmse_z_imm,
    ground_truth,
    estimates,
    _measurements_used,
    _model_outputs,
        _model_probs,
    x_pred,
    r_p,
    az_p
    ) = run_imm_3D(
        num_cv=num_cv,
        num_ca=num_ca,
        num_ct=num_ct,
        PI=PI,
        q_cv=q_cv,
        q_ca=q_ca,
        q_ct=q_ct,
        meas_noise=meas_noise,
        init_weights=init_weights,
        measurements=meas_cart,
        true_pos=gt_cart,
    )

    # Always derive spherical estimate from CURRENT IMM Cartesian output.
    estimates_current = np.asarray(estimates, dtype=float).copy()
    r_f, azm_f, elv_f = cartesian_to_spherical(
        estimates_current[:, 0], estimates_current[:, 1], estimates_current[:, 2]
    )
    # Derive full spherical prediction from IMM-predicted Cartesian positions
    # returned as `x_pred` (shape (N,3)). This produces r_p, az_p, elv_p.
    x_pred = np.asarray(x_pred, dtype=float)
    if x_pred.size == 0:
        # keep whatever r_p/az_p the IMM provided, but ensure elv_p exists
        elv_p = np.asarray([])
    else:
        r_p, az_p, elv_p = cartesian_to_spherical(x_pred[:, 0], x_pred[:, 1], x_pred[:, 2])
    if (not np.isfinite(estimates).all()) or (np.nanmax(np.abs(estimates)) > 1e9):
        raise ValueError("IMM estimates appear unstable or exploding in Cartesian space.")

    estimates_spherical = np.column_stack((r_f, azm_f, elv_f))

    if gt_spherical is not None:
        gt_spherical_current = np.asarray(gt_spherical, dtype=float).copy()
        rmse_results = compute_rmse(estimates_spherical, gt_spherical)
        overall_rmse = rmse_results["overall_rmse"]
        # Cartesian RMSE is intentionally not reported in radar-space evaluation mode.
        rmse_x = rmse_y = rmse_z = None
        rmse_range = rmse_results["rmse_range"]
        rmse_az = rmse_results["rmse_az"]
        rmse_el = rmse_results["rmse_el"]
        r_gt2, azm_gt2, elv_gt2 = r_gt, az_gt, el_gt
        range_check = _range_scale_check(r_f, r_gt)

        # Temporary validation: verify RMSE path uses estimates, not measurements.
        # print("DEBUG RMSE INPUT CHECK")
        # print("r_est[:3] =", r_f[:3])
        # print("r_gt[:3]  =", r_gt[:3])
        # print("r_m[:3]   =", r_m[:3])
        if np.allclose(r_f, r_m, rtol=1e-6, atol=1e-6):
            raise ValueError("Invalid RMSE path: r_est matches measurements exactly.")
    else:
        overall_rmse = rmse_x = rmse_y = rmse_z = None
        rmse_range = rmse_az = rmse_el = None
        r_gt2 = azm_gt2 = elv_gt2 = None
        range_check = None

    r_m2, azm_m2, elv_m2 = r_m, azm_m, elv_m

    # 7. Prediction (all steps)
    # ----------------------------------------
    # r_p = r_f.copy()
    # azm_p = azm_f.copy()

    # ensure r_p/az_p are numpy arrays for plotting
    r_p = np.asarray(r_p)
    az_p = np.asarray(az_p)

    # ----------------------------------------
    # 8. RETURN
    # ----------------------------------------
    return {
        "overall_rmse": overall_rmse,
        "rmse_x": rmse_x,
        "rmse_y": rmse_y,
        "rmse_z": rmse_z,
        "rmse_range": rmse_range,
        "rmse_az": rmse_az,
        "rmse_el": rmse_el,
        "r_gt": r_gt2,
        "az_gt": azm_gt2,
        "elv_gt": elv_gt2,
        "r_m": r_m2,
        "az_m": azm_m2,
        "elv_m": elv_m2,
        "r_f": r_f,
        "az_f": azm_f,
        "elv_f": elv_f,
        "r_p": r_p,
        "az_p": az_p,
        "elv_p": elv_p,
        "range_scale_check": range_check,
    }