import numpy as np

class EKF3D:
    def __init__(self, F, Q, R, x0, P0):
        self.F = F        # 9x9 Transition Matrix
        self.Q = Q        # 9x9 Process Noise
        self.R = R        # 3x3 Measurement Noise
        self.x = x0       # 9x1 State Vector
        self.P = P0       # 9x9 Covariance Matrix
        self.n = len(x0)

    def predict(self):
    # Standard EKF Prediction
        self.x = self.F @ self.x

        # STABILITY INJECTION: 
        # Adding a small 'identity' matrix (Q_floor) ensures the filter 
        # always remains slightly uncertain, allowing it to react to jumps.
        Q_floor = np.eye(9) * 0.05
        self.P = self.F @ self.P @ self.F.T + self.Q + Q_floor

    def h(self, x):
        return np.array([
            [x[0,0]],
            [x[3,0]],
            [x[6,0]]
        ])


    def H_jacobian(self, x):
        H = np.zeros((3, 9))
        H[0, 0] = 1
        H[1, 3] = 1
        H[2, 6] = 1
        return H

    def update(self, z):
        H = self.H_jacobian(self.x)
        z_pred = self.h(self.x)
        y = z - z_pred
        
        S = H @ self.P @ H.T + self.R
        # Add jitter to S to prevent singular matrix errors if x is near 0
        S += np.eye(3) * 1e-6 
        
        S_inv = np.linalg.inv(S)
        K = self.P @ H.T @ S_inv
        
        self.x = self.x + K @ y
        
        # Joseph Form for Numerical Stability:
        # This keeps P positive-definite and prevents 'Collapse'
        I = np.eye(self.n)
        self.P = (I - K @ H) @ self.P @ (I - K @ H).T + K @ self.R @ K.T
        
        # Likelihood for IMM
        val = (y.T @ S_inv @ y).item()
        detS = np.linalg.det(S)
        likelihood = np.exp(-0.5*val) / np.sqrt((2*np.pi)**3 * detS)
        likelihood = max(likelihood,1e-12)

        return max(likelihood, 1e-12)