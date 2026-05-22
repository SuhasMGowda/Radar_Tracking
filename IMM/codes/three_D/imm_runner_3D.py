import numpy as np
from codes.three_D.ekf_3d import EKF3D


def compute_jacobian_spherical_to_cartesian(r, azm, el):
    """
    Compute Jacobian of Cartesian coordinates with respect to spherical coordinates.
    
    Spherical to Cartesian transformation:
        x = r * cos(el) * cos(az)
        y = r * cos(el) * sin(az)
        z = r * sin(el)
    
    Args:
        r: range (meters)
        azm: azimuth (radians)
        el: elevation (radians)
    
    Returns:
        J: 3x3 Jacobian matrix [∂[x,y,z]/∂[r,az,el]]
    """
    cos_az = np.cos(azm)
    sin_az = np.sin(azm)
    cos_el = np.cos(el)
    sin_el = np.sin(el)
    
    # Jacobian matrix: ∂Cartesian/∂Spherical
    J = np.array([
        [cos_el * cos_az,  -r * cos_el * sin_az,  -r * sin_el * cos_az],
        [cos_el * sin_az,   r * cos_el * cos_az,  -r * sin_el * sin_az],
        [sin_el,            0,                      r * cos_el]
    ])
    
    return J


def compute_r_matrix_from_spherical(r, azm, el, r_sigma, az_sigma, el_sigma):
    """
    Compute R matrix (measurement noise covariance in Cartesian coordinates) 
    from spherical measurement noise using Jacobian transformation.
    
    Formula: R = J @ R_Diagonal @ J^T
    
    Where:
        R_Diagonal = diag([r_sigma^2, az_sigma^2, el_sigma^2])
        J = Jacobian of spherical-to-Cartesian transformation
    
    Args:
        r: range (meters)
        azm: azimuth (radians)
        el: elevation (radians)
        r_sigma: range measurement standard deviation
        az_sigma: azimuth measurement standard deviation (radians)
        el_sigma: elevation measurement standard deviation (radians)
    
    Returns:
        R: 3x3 measurement noise covariance matrix in Cartesian coordinates
    """
    # Compute Jacobian
    J = compute_jacobian_spherical_to_cartesian(r, azm, el)
    
    # Create R_Diagonal in spherical space
    R_diagonal = np.diag([r_sigma**2, az_sigma**2, el_sigma**2])
    
    # Transform to Cartesian: R = J @ R_Diagonal @ J^T
    R = J @ R_diagonal @ J.T
    
    return R


def run_imm_3D(num_cv, num_ca, num_ct, PI,
               q_cv=1.0, q_ca=1.0, q_ct=1.0,
               meas_noise=(20, 0.5, 0.2),
               init_weights=None,
               measurements=None,
               true_pos=None):

    # DATA
    if measurements is None:
        raise ValueError("Measurements must be provided")

    dt = 0.1

    # -----------------------------
    # INITIAL STATE
    # -----------------------------
    # vx = np.mean(np.diff(measurements[:5,0]))/dt
    # vy = np.mean(np.diff(measurements[:5,1]))/dt
    # vz = np.mean(np.diff(measurements[:5,2]))/dt
    if len(measurements) > 4:
        v0 = np.mean(np.diff(measurements[:10], axis=0), axis=0) / dt
    else:
        v0 = np.zeros(3)
    vx,vy,vz = v0
    speed = float(np.sqrt(vx**2 + vy**2 + vz**2))
    motion_scale = max(1.0, 1.0 + speed / 100.0)

    # It scales the process noise Q with target speed so the filter reacts faster (less lag) when the object is moving fast.
    q_cv_eff = q_cv * motion_scale
    q_ca_eff = q_ca * motion_scale
    q_ct_eff = q_ct * motion_scale

    x0 = np.zeros((9,1))

    # x0[0,0] = measurements[0,0]
    # x0[1,0] = vx

    # x0[3,0] = measurements[0,1]
    # x0[4,0] = vy

    # x0[6,0] = measurements[0,2]
    # x0[7,0] = vz
    # ----------------------------------------
    #  Convert first measurement to Cartesian
    # ----------------------------------------
    r0, az0, el0 = measurements[0]

    x0_cart = r0 * np.cos(el0) * np.cos(az0)
    y0_cart = r0 * np.cos(el0) * np.sin(az0)
    z0_cart = r0 * np.sin(el0)

    x0[0,0] = x0_cart
    x0[3,0] = y0_cart
    x0[6,0] = z0_cart

    P0 = np.eye(9)*64

    # -----------------------------
    # MOTION MODELS (1D)
    # -----------------------------
    F_CV_1D = np.array([
        [1,dt,0],
        [0,1,0],
        [0,0,0]
    ])

    tau = 10.0
    alpha = np.exp(-dt/tau)

    F_SINGER_1D = np.array([
        [1, dt, 0.5*dt**2],
        [0, 1, dt],
        [0, 0, alpha]
    ])

    F_SINGER = F_SINGER_1D

    omega = 0.1  # initial value (will be updated dynamically)

    F_CT_1D = np.array([
        [1, (np.sin(omega*dt))/omega, (1 - np.cos(omega*dt))/(omega**2)],
        [0, np.cos(omega*dt), np.sin(omega*dt)],
        [0, -omega*np.sin(omega*dt), np.cos(omega*dt)]
    ])


    # expand to 3D
    F_CV = np.kron(np.eye(3),F_CV_1D)
    F_CA = np.kron(np.eye(3),F_SINGER)
    F_CT = np.kron(np.eye(3),F_CT_1D)


    # -----------------------------
    # PROCESS NOISE (1D)
    # -----------------------------
    Q_cv_1d = np.array([
        [dt**3/3,dt**2/2,0],
        [dt**2/2,dt,0],
        [0,0,0]
    ])

    Q_ca_1d = np.array([
        [dt**5/20,dt**4/8,dt**3/6],
        [dt**4/8,dt**3/3,dt**2/2],
        [dt**3/6,dt**2/2,dt]
    ])

    Q_CT_1D = np.array([
        [dt**3/3, dt**2/2, 0],
        [dt**2/2, dt,      0],
        [0,       0,       0]
    ])

    # Conversion to 3D 

    Q_CV = 0.001 * q_cv_eff * np.kron(np.eye(3), Q_cv_1d)
    Q_CA = 0.005  * q_ca_eff * np.kron(np.eye(3), Q_ca_1d)
    Q_CT = 0.005  * q_ct_eff * np.kron(np.eye(3), Q_CT_1D)

    # -----------------------------
    # MEASUREMENT NOISE (CARTESIAN-UPDATE DOMAIN)
    # Input noise follows radar convention:
    #   r_err [m], az_err [rad], el_err [rad]
    # Convert angular noise to Cartesian-equivalent scale.
    # -----------------------------
    r_err, az_err, el_err = map(float, meas_noise)
    if r_err < 0 or az_err < 0 or el_err < 0:
        raise ValueError("Measurement noise terms must be non-negative.")

    # Guard against accidental degree input when calling backend directly.
    if az_err > np.pi:
        az_err = np.deg2rad(az_err)
    if el_err > np.pi:
        el_err = np.deg2rad(el_err)

    # Store spherical measurement noise sigmas for dynamic R computation
    r_sigma_spherical = max(r_err, 1e-3)
    az_sigma_spherical = max(az_err, 1e-3)
    el_sigma_spherical = max(el_err, 1e-3)

    # =====================================================================
    # R MATRIX (Dynamic, computed from spherical measurement noise)
    # =====================================================================
    # Compute initial R using first measurement for filter initialization
    # The R matrix will be updated dynamically for each measurement in the IMM loop
    
    # Extract initial measurement in spherical coordinates
    r_init, az_init, el_init = measurements[0]
    
    # Compute initial R matrix using Jacobian transformation
    R_init = compute_r_matrix_from_spherical(
        r_init, az_init, el_init,
        r_sigma_spherical, az_sigma_spherical, el_sigma_spherical
    )
    
    R = R_init  # Use initial R for filter creation


    # -----------------------------
    # FILTER BANK
    # -----------------------------
    filters=[]

    for _ in range(num_cv):
        filters.append(EKF3D(F_CV,Q_CV,R,x0.copy(),P0.copy()))

    for _ in range(num_ca):
        filters.append(EKF3D(F_CA,Q_CA,R,x0.copy(),P0.copy()))

    for _ in range(num_ct):
        filters.append(EKF3D(F_CT,Q_CT,R,x0.copy(),P0.copy()))


    # -----------------------------
    # IMM PARAMETERS
    # -----------------------------

    num_models = num_cv + num_ca + num_ct
    if init_weights is not None and len(init_weights) == num_models:
        mu = np.array(init_weights)
        mu = mu / np.sum(mu)   # normalize
    else:
        # Default priors tuned for nonlinear and acceleration-heavy motion.
        mu = np.zeros(num_models, dtype=float)
        idx = 0
        if num_cv > 0:
            mu[idx:idx + num_cv] = 0.5 / num_cv
        idx += num_cv
        if num_ca > 0:
            mu[idx:idx + num_ca] = 0.3 / num_ca
        idx += num_ca
        if num_ct > 0:
            mu[idx:idx + num_ct] = 0.2 / num_ct

        s_mu = np.sum(mu)
        if s_mu <= 0:
            mu = np.ones(num_models) / num_models
        else:
            mu = mu / s_mu

    if num_models == 1:
        PI = np.array([[1.0]])
    else:
        PI = np.array(PI) if PI is not None else None
        if PI is None or PI.shape != (num_models, num_models):
            if num_models == 3:
                PI = np.array([
                    [0.90, 0.05, 0.05],
                    [0.05, 0.90, 0.05],
                    [0.05, 0.05, 0.90],
                ], dtype=float)
            else:
                stay = 0.95
                PI = np.full((num_models, num_models), (1 - stay) / (num_models - 1))
                np.fill_diagonal(PI, stay)
        else:
            PI = np.array(PI)
        # -----------------------------
        # NORMALIZE PI (VERY IMPORTANT)
        # -----------------------------
        PI = PI / PI.sum(axis=1, keepdims=True)

    estimates=[]

    model_outputs = [[] for _ in range(num_models)]
    model_probs = []
    prev_v = None
    min_omega = 0.01
    max_omega = 3.0
    # collect combined predicted Cartesian positions (prior to update)
    x_pred_positions = []

    # -----------------------------
    # IMM LOOP
    # -----------------------------
    for z_raw in measurements:

        z=z_raw.reshape(3,1)
        
        # =====================================================================
        # COMPUTE DYNAMIC R MATRIX from current measurement
        # =====================================================================
        r_meas, az_meas, el_meas = z_raw
        R_dynamic = compute_r_matrix_from_spherical(
            r_meas, az_meas, el_meas,
            r_sigma_spherical, az_sigma_spherical, el_sigma_spherical
        )
        
        # Update R matrix for all filters before this measurement
        for j in range(num_models):
            filters[j].R = R_dynamic

        # A. Mixing Probabilities
        c=PI.T@mu
        mu_ij=np.zeros((num_models,num_models))

        for j in range(num_models):
            for i in range(num_models):
                mu_ij[i,j]=PI[i,j]*mu[i]/(c[j]+1e-12)

        # B. Mixing States
        mixed_x=[]
        mixed_P=[]

        for j in range(num_models):

            x_mix=np.zeros((9,1))
            for i in range(num_models):
                x_mix+=mu_ij[i,j]*filters[i].x

            P_mix=np.zeros((9,9))

            for i in range(num_models):
                dx=filters[i].x-x_mix
                P_mix+=mu_ij[i,j]*(filters[i].P+dx@dx.T)

            mixed_x.append(x_mix)
            mixed_P.append(P_mix)

        # C. Filtering
        likelihoods=np.zeros(num_models)

        # --- PREDICTION STORAGE (BEFORE UPDATE) ---
        x_pred = np.zeros((9,1))

        for j in range(num_models):

            filters[j].x = mixed_x[j]
            filters[j].P = mixed_P[j]

            # Prediction step (prior state) - keep a copy for prediction output
            filters[j].predict()
            # store predicted state for this model (will be combined below)
            # copy to avoid being overwritten by update
            if 'x_pred_models' not in locals():
                x_pred_models = [None] * num_models
            x_pred_models[j] = filters[j].x.copy()

            likelihoods[j]=filters[j].update(z)
            # store predicted state BEFORE update
            x_pred += mu[j] * filters[j].x

        # --- NOW UPDATE ---
        for j in range(num_models):
            likelihoods[j] = filters[j].update(z)

        # Store model states
        for j in range(num_models):
            model_outputs[j].append(filters[j].x.copy())

        # Combine predicted model states (prior to update) using current model weights `mu`
        # to form the overall predicted Cartesian position for this timestep.
        try:
            # mu contains prior model weights for this timestep
            x_pred_comb = np.zeros_like(x_pred_models[0])
            for j in range(num_models):
                x_pred_comb += mu[j] * x_pred_models[j]
            # extract position components (x,y,z) from state vector indices 0,3,6
            x_pred_positions.append([float(x_pred_comb[0, 0]), float(x_pred_comb[3, 0]), float(x_pred_comb[6, 0])])
        except Exception:
            # if something unexpected occurs, append NaNs to keep length consistent
            x_pred_positions.append([np.nan, np.nan, np.nan])

        # Store probabilities
        model_probs.append(mu.copy())

        # D. Model Probability Update
        mu = likelihoods * c
        s=np.sum(mu)

        if s>0:
            mu/=s
        else:
            mu=np.ones(num_models)/num_models

        # E.  Combine Estimates
        x_comb=np.zeros((9,1))
        for j in range(num_models):
            x_comb+=mu[j]*filters[j].x

        # --------------------------------------------------
        # Compute velocity
        # --------------------------------------------------
        vx = x_comb[1,0]
        vy = x_comb[4,0]
        vz = x_comb[7,0]

        # --------------------------------------------------
        # Compute acceleration from previous velocity
        # --------------------------------------------------
        if prev_v is not None:
            ax = (vx - prev_v[0]) / dt
            ay = (vy - prev_v[1]) / dt
            az = (vz - prev_v[2]) / dt
        else:
            ax = ay = az = 0.0

        prev_v = (vx, vy, vz)

        # --------------------------------------------------
        # Compute omega
        # --------------------------------------------------
        fAcc = np.sqrt(
            (ay*vz - vy*az)**2 +
            (ax*vz - vx*az)**2 +
            (vx*ay - ax*vy)**2
        )

        fVel = (vx*vx + vy*vy + vz*vz)

        if fVel != 0.0:
            fOmega = fAcc / fVel
        else:
            fOmega = min_omega

        # Clamp omega
        fOmega = max(min_omega, min(fOmega, max_omega))

        # --------------------------------------------------
        # Update CT transition matrix dynamically
        # --------------------------------------------------
        omega = fOmega

        F_CT_1D = np.array([
            [1, (np.sin(omega*dt))/omega, (1 - np.cos(omega*dt))/(omega**2)],
            [0, np.cos(omega*dt), np.sin(omega*dt)],
            [0, -omega*np.sin(omega*dt), np.cos(omega*dt)]
        ])

        F_CT = np.kron(np.eye(3), F_CT_1D)

        # Update ONLY CT models
        for j in range(num_cv + num_ca, num_models):
            filters[j].F = F_CT


        pos_est=np.array([
            x_comb[0,0],
            x_comb[3,0],
            x_comb[6,0]
        ])

        pred_pos = np.array([
            x_pred[0,0],
            x_pred[3,0],
            x_pred[6,0]
        ])

        # Convert to spherical if needed
        r_pred = np.sqrt(pred_pos[0]**2 + pred_pos[1]**2 + pred_pos[2]**2)
        az_pred = np.arctan2(pred_pos[1], pred_pos[0])

        # store these
        if 'r_p' not in locals():
            r_p, az_p = [], []

        r_p.append(r_pred)
        az_p.append(az_pred)

        estimates.append(pos_est)


    estimates = np.asarray(estimates)
    if estimates.ndim != 2 or estimates.shape[1] != 3:
        raise ValueError("Estimates must have shape (N, 3).")

    if true_pos is not None:
        ground_truth = np.asarray(true_pos, dtype=float)
        if ground_truth.shape != estimates.shape:
            raise ValueError("Shape mismatch between estimates and ground truth")

        valid_rows = np.isfinite(estimates).all(axis=1) & np.isfinite(ground_truth).all(axis=1)
        estimates_valid = estimates[valid_rows]
        ground_truth_valid = ground_truth[valid_rows]

        if estimates_valid.shape[0] == 0:
            overall_rmse = None
            rmse_x = rmse_y = rmse_z = None
        else:
            diff = estimates_valid - ground_truth_valid
            overall_rmse = np.sqrt(np.mean(np.sum(diff**2, axis=1)))
            per_dim_rmse = np.sqrt(np.mean(diff**2, axis=0))
            rmse_x, rmse_y, rmse_z = per_dim_rmse
    else:
        ground_truth = None
        overall_rmse = None
        rmse_x = rmse_y = rmse_z = None

    model_outputs = [np.array(m) for m in model_outputs]
    model_probs = np.array(model_probs)

    x_pred_positions = np.asarray(x_pred_positions, dtype=float)

    return (
        overall_rmse,
        rmse_x,
        rmse_y,
        rmse_z,
        ground_truth,
        estimates,
        measurements,
        model_outputs,
        model_probs,
        x_pred_positions,
        r_p,
        az_p
    )