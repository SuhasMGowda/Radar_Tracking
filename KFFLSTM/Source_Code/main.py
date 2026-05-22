"""
main.py
-------
Run inference on a single measurement CSV file.

The CSV is expected to contain only:
    time, range, azimuth, elevation

The backend computes Cartesian x, y, z and the model runs on normalized 6D
features built from both coordinate systems.
"""

import os
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from kalman_filter import DifferentiableKalmanFilter
from lstm_modules import LSTMAModule, LSTMQModule, LSTMRModule, cartesian_to_spherical_torch
from radar_io import load_spherical_csv

try:
    import plotly.graph_objects as go
except ImportError:
    raise SystemExit("plotly is required. Install with: pip install plotly")


CONFIG = {
    "measurements_csv": "measurements.csv",
    "checkpoint_dir": "Results/checkpoints",
    "output_dir": "Results/plots/main",
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "show_in_browser": True,
    "save_html": True,
    "animation_step": 5,
}


class KFFLSTMModel(nn.Module):
    def __init__(
        self,
        state_dim=9,
        lstm_A_hidden=256,
        lstm_A_layers=2,
        lstm_Q_hidden=128,
        lstm_Q_layers=1,
        lstm_R_hidden=64,
        lstm_R_layers=1,
        dt=1.0,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.lstm_A = LSTMAModule(state_dim, lstm_A_hidden, lstm_A_layers, dt=dt)
        self.lstm_Q = LSTMQModule(state_dim, lstm_Q_hidden, lstm_Q_layers)
        self.lstm_R = LSTMRModule(3, lstm_R_hidden, lstm_R_layers)
        self.kf = DifferentiableKalmanFilter(state_dim, dt)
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

    def reset_sequence(self, x0: torch.Tensor, p0: Optional[torch.Tensor] = None):
        self.lstm_A.reset_hidden()
        self.lstm_Q.reset_hidden()
        self.lstm_R.reset_hidden()
        self.kf.reset(x0, p0)

    def _state_to_feature_input(self, x_state_or_cart_norm: torch.Tensor) -> torch.Tensor:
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
        z_cart = z_cart_norm * self._cart_std + self._cart_mean
        z_6d = torch.cat([z_cart, z_sph_raw], dim=-1)
        return (z_6d - self._feature_mean) / self._feature_std

    def forward_step(self, z_cart_norm: torch.Tensor, z_sph_raw: torch.Tensor):
        a_mat = self.lstm_A(self._state_to_feature_input(self.kf.x))
        x_prior_tmp, _ = self.kf.predict(
            a_mat,
            torch.zeros(
                z_cart_norm.shape[0],
                self.state_dim,
                self.state_dim,
                device=z_cart_norm.device,
                dtype=z_cart_norm.dtype,
            ),
        )
        q_mat = self.lstm_Q(self._state_to_feature_input(x_prior_tmp))
        r_mat = self.lstm_R(self._measurement_to_feature_input(z_cart_norm, z_sph_raw))
        return (*self.kf(z_cart_norm, a_mat, q_mat, r_mat), r_mat)


def _load_model(checkpoint_dir: str, device: torch.device) -> KFFLSTMModel:
    path = os.path.join(checkpoint_dir, "best_model.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: '{path}'. Run train.py first.")

    ckpt = torch.load(path, map_location=device)
    cfg = ckpt["config"]
    if cfg.get("state_dim") != 9 or cfg.get("model_version") != "kinematic_9d_structured_A_rad":
        raise ValueError(
            "This checkpoint was not trained with the radians-only 9D kinematic model. "
            "Retrain KFFLSTM after converting azimuth/elevation CSV values to radians."
        )
    model = KFFLSTMModel(
        state_dim=cfg["state_dim"],
        lstm_A_hidden=cfg["lstm_A_hidden"],
        lstm_A_layers=cfg["lstm_A_layers"],
        lstm_Q_hidden=cfg["lstm_Q_hidden"],
        lstm_Q_layers=cfg["lstm_Q_layers"],
        lstm_R_hidden=cfg["lstm_R_hidden"],
        lstm_R_layers=cfg["lstm_R_layers"],
        dt=cfg["dt"],
    )
    try:
        model.load_state_dict(ckpt["model_state_dict"])
    except RuntimeError as exc:
        raise ValueError(
            "This checkpoint was trained with an older model layout. "
            "Retrain so the model uses spherical inputs plus backend-computed x, y, z."
        ) from exc
    model.to(device).eval()
    print(f"[main] Model loaded  epoch={ckpt['epoch']}  train_loss={ckpt['loss']:.6f}")
    return model


def _run_inference(
    model: KFFLSTMModel,
    meas_cart_np: np.ndarray,
    meas_sph_np: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    meas_cart = torch.tensor(meas_cart_np, dtype=torch.float32)
    meas_sph = torch.tensor(meas_sph_np, dtype=torch.float32)

    cart_mean = meas_cart.mean(dim=0)
    cart_std = meas_cart.std(dim=0).clamp(min=1e-3)
    meas_cart_norm = ((meas_cart - cart_mean) / cart_std).to(device)

    feature_tensor = torch.cat([meas_cart, meas_sph], dim=-1)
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

    out = []
    with torch.no_grad():
        for t in range(meas_cart_norm.shape[0]):
            z_cart = meas_cart_norm[t : t + 1]
            z_sph = meas_sph[t : t + 1].to(device)
            x_upd, *_ = model.forward_step(z_cart, z_sph)
            out.append(x_upd[:, :3].squeeze(0).cpu())

    est_norm = torch.stack(out)
    return (est_norm * cart_std + cart_mean).numpy()


_C = {"meas": "#e74c3c", "est": "#3498db"}
_DARK_BG = "rgb(12, 12, 22)"
_SCENE_BG = "rgb(18, 18, 35)"
_AXIS_BG = "rgb(25, 25, 45)"
_GRID = "rgba(100,100,130,0.5)"
_FONT = dict(color="white", family="monospace")


def _scene(ref: np.ndarray, pad: float = 5.0) -> dict:
    return dict(
        bgcolor=_SCENE_BG,
        xaxis=dict(title="X", backgroundcolor=_AXIS_BG, gridcolor=_GRID, range=[ref[:, 0].min() - pad, ref[:, 0].max() + pad]),
        yaxis=dict(title="Y", backgroundcolor=_AXIS_BG, gridcolor=_GRID, range=[ref[:, 1].min() - pad, ref[:, 1].max() + pad]),
        zaxis=dict(title="Z", backgroundcolor=_AXIS_BG, gridcolor=_GRID, range=[ref[:, 2].min() - pad, ref[:, 2].max() + pad]),
    )


def fig_3d(stem: str, meas: np.ndarray, est: np.ndarray) -> go.Figure:
    fig = go.Figure(
        layout=go.Layout(
            title=dict(text=f"KFFLSTM - Estimate vs Measurements: {stem}", font=dict(size=16, color="white"), x=0.5),
            scene=_scene(meas),
            paper_bgcolor=_DARK_BG,
            font=_FONT,
            legend=dict(bgcolor="rgba(0,0,0,0.4)", bordercolor="rgba(255,255,255,0.15)", borderwidth=1),
            margin=dict(l=0, r=0, b=0, t=50),
            height=750,
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=meas[:, 0],
            y=meas[:, 1],
            z=meas[:, 2],
            mode="markers",
            name="Raw Measurements",
            marker=dict(color=_C["meas"], size=2, opacity=0.5),
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=est[:, 0],
            y=est[:, 1],
            z=est[:, 2],
            mode="markers",
            name="KFFLSTM Estimate",
            marker=dict(color=_C["est"], size=3),
        )
    )
    return fig


def fig_animated(
    stem: str,
    meas: np.ndarray,
    est: np.ndarray,
    time_axis: np.ndarray,
    frame_step: int = 5,
) -> go.Figure:
    total = len(est)
    keyframes = list(range(frame_step, total + 1, frame_step))
    if not keyframes or keyframes[-1] != total:
        keyframes.append(total)

    frames = []
    slider_steps = []
    for end in keyframes:
        frames.append(
            go.Frame(
                name=str(end),
                data=[
                    go.Scatter3d(
                        x=meas[:, 0],
                        y=meas[:, 1],
                        z=meas[:, 2],
                        mode="markers",
                        name="Measurements",
                        marker=dict(color=_C["meas"], size=2, opacity=0.3),
                    ),
                    go.Scatter3d(
                        x=est[:end, 0],
                        y=est[:end, 1],
                        z=est[:end, 2],
                        mode="markers",
                        name="KFFLSTM Estimate",
                        marker=dict(color=_C["est"], size=3),
                    ),
                    go.Scatter3d(
                        x=[est[end - 1, 0]],
                        y=[est[end - 1, 1]],
                        z=[est[end - 1, 2]],
                        mode="markers",
                        showlegend=False,
                        marker=dict(color=_C["est"], size=8, symbol="diamond"),
                    ),
                ],
            )
        )
        slider_steps.append(
            dict(
                args=[[str(end)], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}],
                label=f"{float(time_axis[end - 1]):.2f}s",
                method="animate",
            )
        )

    layout = go.Layout(
        title=dict(text=f"KFFLSTM - Animated Estimate: {stem}", font=dict(size=16, color="white"), x=0.5),
        scene=_scene(meas),
        paper_bgcolor=_DARK_BG,
        font=_FONT,
        legend=dict(bgcolor="rgba(0,0,0,0.4)"),
        height=800,
        margin=dict(l=0, r=0, b=100, t=50),
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                x=0.5,
                xanchor="center",
                y=-0.04,
                yanchor="top",
                buttons=[
                    dict(
                        label="Play",
                        method="animate",
                        args=[None, {"frame": {"duration": 40, "redraw": True}, "fromcurrent": True, "transition": {"duration": 0}}],
                    ),
                    dict(
                        label="Pause",
                        method="animate",
                        args=[[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}],
                    ),
                ],
            )
        ],
        sliders=[
            dict(
                active=0,
                x=0,
                y=0,
                len=1.0,
                currentvalue=dict(prefix="Time: ", visible=True, font=dict(size=13, color="white")),
                pad=dict(b=10, t=55),
                steps=slider_steps,
            )
        ],
    )

    init = min(frame_step, total)
    return go.Figure(
        data=[
            go.Scatter3d(x=meas[:, 0], y=meas[:, 1], z=meas[:, 2], mode="markers", name="Measurements", marker=dict(color=_C["meas"], size=2, opacity=0.3)),
            go.Scatter3d(x=est[:init, 0], y=est[:init, 1], z=est[:init, 2], mode="markers", name="KFFLSTM Estimate", marker=dict(color=_C["est"], size=3)),
        ],
        layout=layout,
        frames=frames,
    )


def _emit(fig: go.Figure, path: str, show: bool, save: bool) -> None:
    if save:
        fig.write_html(path, include_plotlyjs="cdn")
        print(f"[main] Saved  -> {path}")
    if show:
        fig.show()


def main() -> None:
    cfg = CONFIG
    device = torch.device(cfg["device"])
    os.makedirs(cfg["output_dir"], exist_ok=True)

    print("=" * 55)
    print("  KFFLSTM - Single-File Inference")
    print("=" * 55)

    csv_path = cfg["measurements_csv"]
    print(f"[main] Loading  {csv_path}")
    seq = load_spherical_csv(csv_path)
    meas = seq.cartesian
    meas_sph = seq.spherical
    time_axis = seq.time
    stem = os.path.splitext(os.path.basename(csv_path))[0]
    print(f"[main] Sequence : {stem}  ({len(meas)} steps)")
    print(f"[main] Time span : {float(time_axis[0]):.3f}s -> {float(time_axis[-1]):.3f}s")

    model = _load_model(cfg["checkpoint_dir"], device)
    print("[main] Running inference")
    est = _run_inference(model, meas, meas_sph, device)
    print("[main] Done.")

    spread = np.linalg.norm(est - meas, axis=-1)
    print(f"[main] Mean distance (estimate vs raw meas): {spread.mean():.4f}")
    print(f"[main] Max  distance (estimate vs raw meas): {spread.max():.4f}")

    print("\n[main] Generating plots")
    out = cfg["output_dir"]
    _emit(fig_3d(stem, meas, est), os.path.join(out, f"{stem}_3d.html"), cfg["show_in_browser"], cfg["save_html"])
    _emit(
        fig_animated(stem, meas, est, time_axis, cfg["animation_step"]),
        os.path.join(out, f"{stem}_animated.html"),
        cfg["show_in_browser"],
        cfg["save_html"],
    )

    print("\n[main] Done.")


if __name__ == "__main__":
    main()
