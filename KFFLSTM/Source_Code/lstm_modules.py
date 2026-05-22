"""
lstm_modules.py
---------------
LSTM modules that predict Kalman Filter matrices.

The tracker uses a 9D kinematic state:
    [x, y, z, vx, vy, vz, ax, ay, az]

LSTM-A returns a structured 9x9 transition matrix. It is built as a learned
mixture of physical motion models (CV, CA, left turn, right turn) plus a small
bounded residual. This keeps straight tracks straight while still allowing
curved and accelerating targets.

All LSTMs consume 6D features:
    [x, y, z, range, azimuth, elevation]
"""

import math

import torch
import torch.nn as nn


FEATURE_DIM = 6
MEAS_DIM = 3


def _make_spd_from_cholesky(L_vec: torch.Tensor, dim: int) -> torch.Tensor:
    """Build an SPD matrix from lower-triangular Cholesky factors."""
    batch_shape = L_vec.shape[:-1]
    device = L_vec.device
    dtype = L_vec.dtype

    L = torch.zeros(*batch_shape, dim, dim, device=device, dtype=dtype)
    idx = torch.tril_indices(dim, dim, device=device)
    L[..., idx[0], idx[1]] = L_vec

    raw_diag = L.diagonal(dim1=-2, dim2=-1).float().clamp(-6.0, 6.0)
    diag_vals = torch.exp(raw_diag).to(dtype)
    L = L.clone()
    diag_idx = torch.arange(dim, device=device)
    L[..., diag_idx, diag_idx] = diag_vals
    return L @ L.transpose(-1, -2)


def cartesian_to_spherical_torch(x_cart: torch.Tensor) -> torch.Tensor:
    """Convert Cartesian coordinates to [range, azimuth_rad, elevation_rad]."""
    range_val = torch.sqrt(x_cart[:, 0] ** 2 + x_cart[:, 1] ** 2 + x_cart[:, 2] ** 2 + 1e-8)
    azimuth_rad = torch.atan2(x_cart[:, 1], x_cart[:, 0])
    azimuth_rad = torch.remainder(azimuth_rad, 2.0 * math.pi)
    elevation_rad = torch.asin(torch.clamp(x_cart[:, 2] / range_val, -1.0, 1.0))
    return torch.stack([range_val, azimuth_rad, elevation_rad], dim=-1)


def _cv_matrix(dt: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    A = torch.eye(9, device=device, dtype=dtype)
    A[0, 3] = dt
    A[1, 4] = dt
    A[2, 5] = dt
    A[6, 6] = 0.0
    A[7, 7] = 0.0
    A[8, 8] = 0.0
    return A


def _ca_matrix(dt: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    A = torch.eye(9, device=device, dtype=dtype)
    half_dt2 = 0.5 * dt * dt
    A[0, 3] = dt
    A[1, 4] = dt
    A[2, 5] = dt
    A[0, 6] = half_dt2
    A[1, 7] = half_dt2
    A[2, 8] = half_dt2
    A[3, 6] = dt
    A[4, 7] = dt
    A[5, 8] = dt
    return A


def _ct_matrix(
    dt: float,
    omega: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Coordinated turn in XY with constant-acceleration behavior in Z."""
    A = torch.eye(9, device=device, dtype=dtype)
    w = float(omega)
    s = math.sin(w * dt)
    c = math.cos(w * dt)

    A[0, 3] = s / w
    A[0, 4] = -(1.0 - c) / w
    A[1, 3] = (1.0 - c) / w
    A[1, 4] = s / w
    A[2, 5] = dt
    A[2, 8] = 0.5 * dt * dt

    A[3, 3] = c
    A[3, 4] = -s
    A[4, 3] = s
    A[4, 4] = c
    A[5, 8] = dt

    A[6, 6] = c
    A[6, 7] = -s
    A[7, 6] = s
    A[7, 7] = c
    return A


class LSTMAModule(nn.Module):
    """
    Predicts a structured 9x9 transition matrix for the 9D kinematic state.

    The matrix is:
        A = sum_i softmax(logits)_i * A_i + residual_scale * tanh(R)

    where A_i are CV, CA, left-turn, and right-turn matrices.
    """

    def __init__(
        self,
        state_dim: int = 9,
        hidden_size: int = 256,
        num_layers: int = 2,
        dt: float = 1.0,
        turn_rate: float = 0.08,
        residual_scale: float = 0.03,
    ):
        super().__init__()
        if state_dim != 9:
            raise ValueError("LSTMAModule expects state_dim=9 for the kinematic model.")
        self.state_dim = state_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dt = dt
        self.turn_rate = turn_rate
        self.residual_scale = residual_scale
        self.num_modes = 4
        self.output_dim = self.num_modes + state_dim * state_dim

        self.lstm = nn.LSTM(
            input_size=FEATURE_DIM,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, self.output_dim)

        for name, param in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                param.data.zero_()

        nn.init.uniform_(self.fc.weight, -0.001, 0.001)
        with torch.no_grad():
            self.fc.bias.zero_()
            # Start near constant velocity so straight tracks are linear before training.
            self.fc.bias[: self.num_modes] = torch.tensor([3.0, 0.5, -1.0, -1.0])

        self.hidden = None

    def reset_hidden(self):
        self.hidden = None

    def detach_hidden(self):
        if self.hidden is not None:
            h, c = self.hidden
            self.hidden = (h.detach(), c.detach())

    def _mode_bank(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.stack(
            [
                _cv_matrix(self.dt, device, dtype),
                _ca_matrix(self.dt, device, dtype),
                _ct_matrix(self.dt, self.turn_rate, device, dtype),
                _ct_matrix(self.dt, -self.turn_rate, device, dtype),
            ],
            dim=0,
        )

    def forward(self, x_6d: torch.Tensor) -> torch.Tensor:
        lstm_in = x_6d.unsqueeze(1)
        out, self.hidden = self.lstm(lstm_in, self.hidden)
        out = out.squeeze(1)
        raw = self.fc(out)

        logits = raw[:, : self.num_modes]
        residual = raw[:, self.num_modes :].view(-1, self.state_dim, self.state_dim)

        weights = torch.softmax(logits.float(), dim=-1).to(raw.dtype)
        modes = self._mode_bank(raw.device, raw.dtype)
        base = torch.einsum("bm,mij->bij", weights, modes)
        return base + self.residual_scale * torch.tanh(residual)


class LSTMQModule(nn.Module):
    """Predicts the 9x9 process noise covariance Q from 6D position features."""

    def __init__(self, state_dim: int = 9, hidden_size: int = 128, num_layers: int = 1):
        super().__init__()
        self.state_dim = state_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.chol_dim = state_dim * (state_dim + 1) // 2

        self.lstm = nn.LSTM(
            input_size=FEATURE_DIM,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, self.chol_dim)

        for name, param in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                param.data.zero_()

        nn.init.uniform_(self.fc.weight, -0.001, 0.001)
        with torch.no_grad():
            bias = torch.zeros(self.chol_dim)
            diag_idx = [i * (i + 1) // 2 + i for i in range(state_dim)]
            bias[diag_idx] = -0.5
            self.fc.bias.copy_(bias)

        self.hidden = None

    def reset_hidden(self):
        self.hidden = None

    def detach_hidden(self):
        if self.hidden is not None:
            h, c = self.hidden
            self.hidden = (h.detach(), c.detach())

    def forward(self, x_6d: torch.Tensor) -> torch.Tensor:
        lstm_in = x_6d.unsqueeze(1)
        out, self.hidden = self.lstm(lstm_in, self.hidden)
        out = out.squeeze(1)
        return _make_spd_from_cholesky(self.fc(out), self.state_dim)


class LSTMRModule(nn.Module):
    """Predicts the 3x3 measurement noise covariance R from 6D measurement features."""

    def __init__(self, meas_dim: int = MEAS_DIM, hidden_size: int = 64, num_layers: int = 1):
        super().__init__()
        self.meas_dim = meas_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.chol_dim = meas_dim * (meas_dim + 1) // 2

        self.lstm = nn.LSTM(
            input_size=FEATURE_DIM,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, self.chol_dim)

        for name, param in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                param.data.zero_()

        nn.init.uniform_(self.fc.weight, -0.001, 0.001)
        with torch.no_grad():
            bias = torch.zeros(self.chol_dim)
            diag_idx = [i * (i + 1) // 2 + i for i in range(meas_dim)]
            bias[diag_idx] = 0.3
            self.fc.bias.copy_(bias)

        self.hidden = None

    def reset_hidden(self):
        self.hidden = None

    def detach_hidden(self):
        if self.hidden is not None:
            h, c = self.hidden
            self.hidden = (h.detach(), c.detach())

    def forward(self, z_6d: torch.Tensor) -> torch.Tensor:
        lstm_in = z_6d.unsqueeze(1)
        out, self.hidden = self.lstm(lstm_in, self.hidden)
        out = out.squeeze(1)
        return _make_spd_from_cholesky(self.fc(out), self.meas_dim)
