import numpy as np

class KalmanFilter:
    def __init__(self, A, Q, H, R, x0, P0):
        self.A = A  # state transition matrix
        self.Q = Q  # process noise covariance
        self.H = H  # measurement matrix
        self.R = R  # measurement covariance
        self.x = x0 # initial state
        self.P = P0 #initial covariance

        self.n = x0.shape[0]

    def predict(self):
        self.x = self.A @ self.x
        self.P = self.A @ self.P @ self.A.T + self.Q

    def update(self, z):

        # z : measurement 

        # error
        error = z - self.H @ self.x

        # innovation covariance
        S = self.H @ self.P @ self.H.T + self.R

        # kalman gain
        K = self.P @ self.H.T @ np.linalg.inv(S)

        # State update
        self.x = self.x + K @ error

        # covariance update
        I = np.eye(self.n)
        self.P = (I - K @ self.H) @ self.P

        return error, S
