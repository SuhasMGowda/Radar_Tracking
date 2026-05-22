from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from .kalman_filter import DifferentiableKalmanFilter
from .lstm_modules import LSTMAModule, LSTMQModule, LSTMRModule, cartesian_to_spherical_torch
from .radar_io import (
    assert_matching_time,
    cartesian_to_spherical,
    circular_diff_rad,
    cross_correlation_lag_samples,
    load_spherical_csv,
)


@dataclass
class InferenceResult:
    """Container for inference outputs and metrics."""

    time: np.ndarray
    meas_sph: np.ndarray
    prior_sph: np.ndarray
    est_sph: np.ndarray
    meas_cart: np.ndarray
    prior_cart: np.ndarray
    est_cart: np.ndarray
    gt_sph: Optional[np.ndarray]
    gt_cart: Optional[np.ndarray]
    elapsed_s: float
    metrics: Optional[dict]


class KFFLSTMModel(nn.Module):
    """
    Kalman Filter with LSTM-predicted matrices.

    The KF state is 9D kinematic:
    [x, y, z, vx, vy, vz, ax, ay, az].

    The LSTMs consume normalized 6D position features:
    [x, y, z, range, azimuth, elevation].
    """

    def __init__(self, cfg: dict):
        super().__init__()
        sd = cfg["state_dim"]
        self.state_dim = sd
        self.lstm_A = LSTMAModule(sd, cfg["lstm_A_hidden"], cfg["lstm_A_layers"], dt=cfg["dt"])
        self.lstm_Q = LSTMQModule(sd, cfg["lstm_Q_hidden"], cfg["lstm_Q_layers"])
        self.lstm_R = LSTMRModule(3, cfg["lstm_R_hidden"], cfg["lstm_R_layers"])
        self.kf = DifferentiableKalmanFilter(sd, cfg["dt"])
        self._cart_mean: Optional[torch.Tensor] = None
        self._cart_std: Optional[torch.Tensor] = None
        self._feature_mean: Optional[torch.Tensor] = None
        self._feature_std: Optional[torch.Tensor] = None

    def set_normalization_stats(
        self,
        cart_mean: torch.Tensor,
        cart_std: torch.Tensor,
        feature_mean: torch.Tensor,
        feature_std: torch.Tensor,
    ) -> None:
        self._cart_mean = cart_mean
        self._cart_std = cart_std
        self._feature_mean = feature_mean
        self._feature_std = feature_std

    def reset_sequence(self, x0: torch.Tensor):
        """Reset all hidden states and initialize KF with x0."""
        self.lstm_A.reset_hidden()
        self.lstm_Q.reset_hidden()
        self.lstm_R.reset_hidden()
        self.kf.reset(x0)

    def _state_to_feature_input(self, x_state_or_cart_norm: torch.Tensor) -> torch.Tensor:
        if any(
            stat is None
            for stat in (self._cart_mean, self._cart_std, self._feature_mean, self._feature_std)
        ):
            raise RuntimeError("Normalization stats must be set before inference.")

        x_cart_norm = x_state_or_cart_norm[:, :3]
        x_cart = x_cart_norm * self._cart_std + self._cart_mean
        x_sph = cartesian_to_spherical_torch(x_cart)
        x_6d = torch.cat([x_cart, x_sph], dim=-1)
        return (x_6d - self._feature_mean) / self._feature_std

    def _measurement_to_feature_input(
        self,
        z_cart_norm: torch.Tensor,
        z_sph_raw: torch.Tensor,
    ) -> torch.Tensor:
        if any(
            stat is None
            for stat in (self._cart_mean, self._cart_std, self._feature_mean, self._feature_std)
        ):
            raise RuntimeError("Normalization stats must be set before inference.")

        z_cart = z_cart_norm * self._cart_std + self._cart_mean
        z_6d = torch.cat([z_cart, z_sph_raw], dim=-1)
        return (z_6d - self._feature_mean) / self._feature_std

    def forward_step(
        self,
        z_cart_norm: torch.Tensor,
        z_sph_raw: torch.Tensor,
    ):
        """
        Single forward step with raw 6D features for the LSTMs and normalized
        Cartesian measurements for the KF update.
        """

        x_6d = self._state_to_feature_input(self.kf.x)
        A = self.lstm_A(x_6d)

        x_prior_cart_norm, _ = self.kf.predict(
            A,
            torch.zeros(
                z_cart_norm.shape[0],
                self.state_dim,
                self.state_dim,
                device=z_cart_norm.device,
                dtype=z_cart_norm.dtype,
            ),
        )

        x_prior_6d = self._state_to_feature_input(x_prior_cart_norm)
        Q = self.lstm_Q(x_prior_6d)

        z_6d = self._measurement_to_feature_input(z_cart_norm, z_sph_raw)
        R = self.lstm_R(z_6d)

        return (*self.kf(z_cart_norm, A, Q, R), R)


def _load_model(model_path: str, device: torch.device) -> KFFLSTMModel:
    """Load trained model from checkpoint."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: '{model_path}'")

    ckpt = torch.load(model_path, map_location=device)
    cfg = ckpt.get("config")
    if not cfg:
        raise ValueError("Invalid checkpoint: missing 'config'.")
    if cfg.get("state_dim") != 9 or cfg.get("model_version") != "kinematic_9d_structured_A_rad":
        raise ValueError(
            "This checkpoint was not trained with the radians-only 9D kinematic model. "
            "Retrain KFFLSTM after converting azimuth/elevation CSV values to radians."
        )

    model = KFFLSTMModel(cfg)
    try:
        model.load_state_dict(ckpt["model_state_dict"])
    except RuntimeError as exc:
        raise ValueError(
            "This checkpoint does not match the current 6D model. "
            "Retrain the model so it uses spherical inputs plus backend-computed x, y, z."
        ) from exc
    model.to(device).eval()
    return model


def _infer(
    model: KFFLSTMModel,
    meas_cart: np.ndarray,
    meas_sph: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run inference on measurement sequence.

    The KF operates on normalized Cartesian coordinates, while the LSTMs use a
    normalized 6D feature vector built from raw Cartesian and raw spherical values.
    """

    meas_cart_tensor = torch.tensor(meas_cart, dtype=torch.float32)
    meas_sph_tensor = torch.tensor(meas_sph, dtype=torch.float32)

    cart_mean = meas_cart_tensor.mean(dim=0)
    cart_std = meas_cart_tensor.std(dim=0).clamp(min=1e-3)
    meas_cart_norm = ((meas_cart_tensor - cart_mean) / cart_std).to(device)

    feature_tensor = torch.cat([meas_cart_tensor, meas_sph_tensor], dim=-1)
    feature_mean = feature_tensor.mean(dim=0)
    feature_std = feature_tensor.std(dim=0).clamp(min=1e-3)

    model.set_normalization_stats(
        cart_mean.unsqueeze(0).to(device),
        cart_std.unsqueeze(0).to(device),
        feature_mean.unsqueeze(0).to(device),
        feature_std.unsqueeze(0).to(device),
    )

    init_steps = min(5, meas_cart_norm.shape[0])
    pos0 = meas_cart_norm[:1].clone()
    if init_steps > 1:
        vel0 = (meas_cart_norm[1:init_steps] - meas_cart_norm[: init_steps - 1]).mean(dim=0, keepdim=True) / model.kf.dt
    else:
        vel0 = torch.zeros_like(pos0)
    if init_steps > 2:
        acc0 = (
            meas_cart_norm[2:init_steps]
            - 2.0 * meas_cart_norm[1 : init_steps - 1]
            + meas_cart_norm[: init_steps - 2]
        ).mean(dim=0, keepdim=True) / (model.kf.dt ** 2)
    else:
        acc0 = torch.zeros_like(pos0)
    x0_init = torch.cat([pos0, vel0, acc0], dim=-1)
    model.reset_sequence(x0_init)

    prior_out = []
    est_out = []
    with torch.no_grad():
        for t in range(meas_cart_norm.shape[0]):
            z_cart = meas_cart_norm[t : t + 1]
            z_sph = meas_sph_tensor[t : t + 1].to(device)
            x_upd, _p_upd, x_prior, *_rest = model.forward_step(z_cart, z_sph)
            prior_out.append(x_prior[:, :3].squeeze(0).cpu())
            est_out.append(x_upd[:, :3].squeeze(0).cpu())

    prior_norm = torch.stack(prior_out)
    est_norm = torch.stack(est_out)
    prior_cart = (prior_norm * cart_std + cart_mean).numpy()
    est_cart = (est_norm * cart_std + cart_mean).numpy()
    return prior_cart, est_cart


def _compute_metrics(
    prior_cart: np.ndarray,
    est_cart: np.ndarray,
    gt_cart: np.ndarray,
    est_sph: np.ndarray,
    gt_sph: np.ndarray,
) -> dict:
    """Compute error metrics in both coordinate systems."""
    cart_err = est_cart - gt_cart
    prior_err = prior_cart - gt_cart

    range_err = est_sph[:, 0] - gt_sph[:, 0]
    azm_err = circular_diff_rad(est_sph[:, 1], gt_sph[:, 1])
    elv_err = est_sph[:, 2] - gt_sph[:, 2]
    radar_err = np.stack([range_err, azm_err, elv_err], axis=-1)

    lag_x = cross_correlation_lag_samples(gt_cart[:, 0], est_cart[:, 0])
    lag_y = cross_correlation_lag_samples(gt_cart[:, 1], est_cart[:, 1])
    lag_z = cross_correlation_lag_samples(gt_cart[:, 2], est_cart[:, 2])

    return {
        "Prior_Cartesian_RMSE": float(np.sqrt(np.mean(np.sum(prior_err**2, axis=-1)))),
        "Cartesian_RMSE": float(np.sqrt(np.mean(np.sum(cart_err**2, axis=-1)))),
        "Overall_RMSE": float(np.sqrt(np.mean(np.sum(radar_err**2, axis=-1)))),
        "Range_RMSE": float(np.sqrt(np.mean(range_err**2))),
        "Azm_RMSE": float(np.sqrt(np.mean(azm_err**2))),
        "Elv_RMSE": float(np.sqrt(np.mean(elv_err**2))),
        "lag_x": float(lag_x),
        "lag_y": float(lag_y),
        "lag_z": float(lag_z),
        "Lag_samples_max": float(max(abs(lag_x), abs(lag_y), abs(lag_z))),
    }


def run_kfflstm_inference(
    model_pt: str,
    measurement_csv: str,
    gt_csv: Optional[str] = None,
) -> InferenceResult:
    """
    Run KFFLSTM inference on measurement CSV.

    Measurement and ground-truth CSVs are expected to contain only:
    time, range, azimuth, elevation.
    Cartesian x, y, z are computed in the backend.
    """

    meas_seq = load_spherical_csv(measurement_csv)
    gt_seq = load_spherical_csv(gt_csv) if gt_csv else None

    if gt_seq is not None:
        assert_matching_time(meas_seq.time, gt_seq.time, measurement_csv, gt_csv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model(model_pt, device)

    t0 = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
    t1 = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
    if t0 is not None and t1 is not None:
        t0.record()
    start = time.perf_counter()

    prior_cart, est_cart = _infer(model, meas_seq.cartesian, meas_seq.spherical, device)

    if t0 is not None and t1 is not None:
        t1.record()
        torch.cuda.synchronize()
        elapsed_s = float(t0.elapsed_time(t1) / 1000.0)
    else:
        elapsed_s = float(time.perf_counter() - start)

    prior_sph = cartesian_to_spherical(
        prior_cart[:, 0],
        prior_cart[:, 1],
        prior_cart[:, 2],
    )
    est_sph = cartesian_to_spherical(est_cart[:, 0], est_cart[:, 1], est_cart[:, 2])

    metrics = None
    if gt_seq is not None:
        metrics = _compute_metrics(prior_cart, est_cart, gt_seq.cartesian, est_sph, gt_seq.spherical)

    return InferenceResult(
        time=meas_seq.time,
        meas_sph=meas_seq.spherical,
        prior_sph=prior_sph,
        est_sph=est_sph,
        meas_cart=meas_seq.cartesian,
        prior_cart=prior_cart,
        est_cart=est_cart,
        gt_sph=gt_seq.spherical if gt_seq is not None else None,
        gt_cart=gt_seq.cartesian if gt_seq is not None else None,
        elapsed_s=elapsed_s,
        metrics=metrics,
    )
