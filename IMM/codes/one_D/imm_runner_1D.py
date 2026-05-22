import numpy as np
from IMM.data.generate_dataset import generate_nonlinear_data
from IMM.filters.ekf_3state import EKF3State

def run_imm(q_cv, q_ca, q_ct, seed=0):
    # 1. Generate nonlinear data
    true_pos, measurements = generate_nonlinear_data(N=100, seed=seed)

    dt = 1.0

    # 2. Motion Models (CV, CA, CT)
    F_CV = np.array([
        [1, dt, 0],
        [0, 1,  0],
        [0, 0,  1]
    ])

    F_CA = np.array([
        [1, dt, 0.5*dt**2],
        [0, 1, dt],
        [0, 0, 1]
    ])

    omega = 0.1
    F_CT = np.array([
        [1,
         np.sin(omega*dt)/omega,
         (1-np.cos(omega*dt))/(omega**2)],

        [0,
         np.cos(omega*dt),
         np.sin(omega*dt)/omega],

        [0,
         -omega*np.sin(omega*dt),
         np.cos(omega*dt)]
    ])

    # -----------------------------
    # 3. Process Noise (scaled)
    # -----------------------------
    Q_base = np.array([
        [dt**5/20, dt**4/8, dt**3/6],
        [dt**4/8,  dt**3/3, dt**2/2],
        [dt**3/6,  dt**2/2, dt]
    ])

    Q_CV = q_cv * Q_base
    Q_CA = q_ca * Q_base
    Q_CT = q_ct * Q_base

    # Measurement noise (paper)
    R = np.array([[1]])

    # Initial state
    x0 = np.array([[0.0],
                [0.0],
                [0.0]])
    P0 = np.eye(3) * 100

    # -----------------------------
    # 4. Create EKF models
    # -----------------------------
    filters = [
        EKF3State(F_CV, Q_CV, R, x0.copy(), P0.copy()),
        EKF3State(F_CA, Q_CA, R, x0.copy(), P0.copy()),
        EKF3State(F_CT, Q_CT, R, x0.copy(), P0.copy())
    ]

    num_models = 3

    # IMM parameters
    mu = np.array([1/3, 1/3, 1/3])
    PI = np.array([
        [0.9, 0.05, 0.05],
        [0.05, 0.9, 0.05],
        [0.05, 0.05, 0.9]
    ])

    estimates = []

    # -----------------------------
    # 5. IMM Loop
    # -----------------------------
    for z in measurements:
        z = np.array([[z]])

        # Mixing probabilities
        c = PI.T @ mu
        mu_ij = np.zeros((num_models, num_models))

        for j in range(num_models):
            for i in range(num_models):
                mu_ij[i, j] = PI[i, j] * mu[i] / c[j]

        # Mixing
        mixed_x = []
        mixed_P = []

        for j in range(num_models):
            x_mix = sum(mu_ij[i, j] * filters[i].x for i in range(num_models))

            P_mix = np.zeros((3,3))
            for i in range(num_models):
                dx = filters[i].x - x_mix
                P_mix += mu_ij[i, j] * (filters[i].P + dx @ dx.T)

            mixed_x.append(x_mix)
            mixed_P.append(P_mix)

        # Model filtering
        likelihoods = np.zeros(num_models)

        for j in range(num_models):
            filters[j].x = mixed_x[j]
            filters[j].P = mixed_P[j]

            filters[j].predict()
            likelihoods[j] = filters[j].update(z)

        # Update model probabilities
        mu = likelihoods * c
        total = np.sum(mu)

        # Prevent division by zero
        if total < 1e-12 or np.isnan(total):
            mu = np.ones(num_models) / num_models
        else:
            mu = mu / total

        # Combined estimate
        x_comb = sum(mu[j] * filters[j].x for j in range(num_models))
        estimates.append(x_comb[0, 0])

    estimates = np.array(estimates)

    # -----------------------------
    # 6. RMSE
    # -----------------------------
    rmse = np.sqrt(np.mean((true_pos - estimates)**2))
    return rmse