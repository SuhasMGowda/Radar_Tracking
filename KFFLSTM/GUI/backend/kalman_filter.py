"""
Differentiable 9D kinematic Kalman Filter.

State:
    [x, y, z, vx, vy, vz, ax, ay, az]

Measurements are 3D Cartesian position. LSTM-A supplies the 9x9 state
transition matrix, LSTM-Q supplies 9x9 process noise, and LSTM-R supplies 3x3
measurement noise.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn


class DifferentiableKalmanFilter(nn.Module):
    """Single-step differentiable Kalman Filter for 9D kinematic tracking."""

    def __init__(
        self,
        state_dim: int = 9,
        dt: float = 1.0,
        meas_dim: int = 3,
        kinematic_smoothing: float = 0.35,
    ):
        super().__init__()
        if state_dim != 9:
            raise ValueError("DifferentiableKalmanFilter expects state_dim=9.")
        if meas_dim != 3:
            raise ValueError("DifferentiableKalmanFilter expects meas_dim=3.")

        self.state_dim = state_dim
        self.meas_dim = meas_dim
        self.dt = dt
        self.kinematic_smoothing = kinematic_smoothing

        H = torch.zeros(meas_dim, state_dim)
        H[:, :meas_dim] = torch.eye(meas_dim)
        self.register_buffer("H", H)

        self.x: Optional[torch.Tensor] = None
        self.P: Optional[torch.Tensor] = None
        self.last_pos: Optional[torch.Tensor] = None
        self.last_vel: Optional[torch.Tensor] = None

    def _position_to_state(self, x0: torch.Tensor) -> torch.Tensor:
        if x0.shape[-1] == self.state_dim:
            return x0.clone()
        if x0.shape[-1] != self.meas_dim:
            raise ValueError(f"reset expects last dim 3 or 9, got {x0.shape[-1]}.")
        zeros = torch.zeros(*x0.shape[:-1], self.state_dim - self.meas_dim, device=x0.device, dtype=x0.dtype)
        return torch.cat([x0, zeros], dim=-1)

    def reset(self, x0: torch.Tensor, P0: Optional[torch.Tensor] = None):
        """Initialize from either a 3D position or a full 9D state."""
        B = x0.shape[0]
        device = x0.device
        dtype = x0.dtype

        self.x = self._position_to_state(x0)
        if P0 is None:
            diag = torch.tensor(
                [1.0, 1.0, 1.0, 4.0, 4.0, 4.0, 8.0, 8.0, 8.0],
                device=device,
                dtype=dtype,
            )
            self.P = torch.diag(diag).unsqueeze(0).expand(B, -1, -1).clone()
        else:
            self.P = P0.clone()

        self.last_pos = self.x[:, :3].clone()
        self.last_vel = self.x[:, 3:6].clone()

    def detach_state(self):
        for name in ("x", "P", "last_pos", "last_vel"):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, value.detach())

    def predict(self, A: torch.Tensor, Q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict full 9D state and covariance."""
        x_prior = (A @ self.x.unsqueeze(-1)).squeeze(-1)
        P_prior = A @ self.P @ A.transpose(-1, -2) + Q
        return x_prior, P_prior

    def update(
        self,
        z: torch.Tensor,
        x_prior: torch.Tensor,
        P_prior: torch.Tensor,
        R: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Standard Kalman position update with Joseph covariance form."""
        B = z.shape[0]
        device = z.device
        dtype = z.dtype
        I = torch.eye(self.state_dim, device=device, dtype=dtype).unsqueeze(0)
        H = self.H.to(device=device, dtype=dtype).unsqueeze(0).expand(B, -1, -1)

        y = z - (H @ x_prior.unsqueeze(-1)).squeeze(-1)
        S = H @ P_prior @ H.transpose(-1, -2) + R

        jitter = 1e-6 * torch.eye(self.meas_dim, device=device, dtype=torch.float32).unsqueeze(0)
        S_stable = S.float() + jitter
        ph_t = (P_prior @ H.transpose(-1, -2)).float()
        K = torch.linalg.solve(
            S_stable.transpose(-1, -2),
            ph_t.transpose(-1, -2),
        ).transpose(-1, -2).to(dtype)

        x_upd = x_prior + (K @ y.unsqueeze(-1)).squeeze(-1)
        I_KH = I - K @ H
        P_upd = I_KH @ P_prior @ I_KH.transpose(-1, -2) + K @ R @ K.transpose(-1, -2)
        return x_upd, P_upd

    def _refresh_kinematics(self, x_upd: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Set velocity/acceleration from consecutive updated positions."""
        pos = x_upd[:, :3]
        prev_pos = self.last_pos if self.last_pos is not None else pos
        prev_vel = self.last_vel if self.last_vel is not None else torch.zeros_like(pos)

        raw_vel = (pos - prev_pos) / self.dt
        raw_acc = (raw_vel - prev_vel) / self.dt
        s = self.kinematic_smoothing
        vel = s * prev_vel + (1.0 - s) * raw_vel
        acc = s * x_upd[:, 6:9] + (1.0 - s) * raw_acc

        x_out = x_upd.clone()
        x_out[:, 3:6] = vel
        x_out[:, 6:9] = acc
        return x_out, vel

    def forward(
        self,
        z: torch.Tensor,
        A: torch.Tensor,
        Q: torch.Tensor,
        R: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x_prior, P_prior = self.predict(A, Q)
        x_upd, P_upd = self.update(z, x_prior, P_prior, R)
        x_upd, vel = self._refresh_kinematics(x_upd)
        acc = x_upd[:, 6:9]

        pos = x_upd[:, :3]
        self.last_pos = pos.detach() if not pos.requires_grad else pos
        self.last_vel = vel.detach() if not vel.requires_grad else vel
        self.x = x_upd
        self.P = P_upd

        return x_upd, P_upd, x_prior, vel, acc, x_upd
