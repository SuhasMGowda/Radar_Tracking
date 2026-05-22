"""
evaluate.py
-----------
Evaluate the trained model on measurement + ground-truth CSV pairs.

Expected CSV schema:
    time, range, azimuth, elevation
"""

import glob
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from lstm_modules import LSTMAModule, LSTMQModule, LSTMRModule, cartesian_to_spherical_torch
from kalman_filter import DifferentiableKalmanFilter
from radar_io import (
    assert_matching_time,
    cartesian_to_spherical,
    cross_correlation_lag_samples,
    circular_diff_rad,
    load_spherical_csv,
)

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    PLOTLY_OK = True
except ImportError:
    PLOTLY_OK = False
    print("[evaluate] WARNING: plotly not installed - graphs will be skipped.")
    print("           Install with: pip install plotly")


CONFIG = {
    "measurements_dir": "Data/Test/Measurements",
    "ground_truth_dir": "Data/Test/Ground_Truth",
    "checkpoint_dir": "Results/checkpoints",
    "output_dir": "Results/plots/eval",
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

    def reset_sequence(self, x0: torch.Tensor, P0: Optional[torch.Tensor] = None):
        self.lstm_A.reset_hidden()
        self.lstm_Q.reset_hidden()
        self.lstm_R.reset_hidden()
        self.kf.reset(x0, P0)

    def _state_to_feature_input(self, x_state_or_cart_norm: torch.Tensor) -> torch.Tensor:
        x_cart_norm = x_state_or_cart_norm[:, :3]
        x_cart = x_cart_norm * self._cart_std + self._cart_mean
        x_sph = cartesian_to_spherical_torch(x_cart)
        x_6d = torch.cat([x_cart, x_sph], dim=-1)
        return (x_6d - self._feature_mean) / self._feature_std

    def _measurement_to_feature_input(self, z_cart_norm: torch.Tensor, z_sph_raw: torch.Tensor) -> torch.Tensor:
        z_cart = z_cart_norm * self._cart_std + self._cart_mean
        z_6d = torch.cat([z_cart, z_sph_raw], dim=-1)
        return (z_6d - self._feature_mean) / self._feature_std

    def forward_step(self, z_cart_norm: torch.Tensor, z_sph_raw: torch.Tensor):
        A = self.lstm_A(self._state_to_feature_input(self.kf.x))
        x_prior_tmp, _ = self.kf.predict(
            A,
            torch.zeros(
                z_cart_norm.shape[0],
                self.state_dim,
                self.state_dim,
                device=z_cart_norm.device,
                dtype=z_cart_norm.dtype,
            ),
        )
        Q = self.lstm_Q(self._state_to_feature_input(x_prior_tmp))
        R = self.lstm_R(self._measurement_to_feature_input(z_cart_norm, z_sph_raw))
        return (*self.kf(z_cart_norm, A, Q, R), R)


def _load_all_pairs(
    measurements_dir: str,
    ground_truth_dir: str,
) -> List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Returns (stem, time, meas_cart, gt_cart, meas_sph, gt_sph)."""
    files = sorted(glob.glob(os.path.join(measurements_dir, "*.csv")))
    if not files:
        raise FileNotFoundError(f"No CSV files in '{measurements_dir}'")

    pairs = []
    for mpath in files:
        fname = os.path.basename(mpath)
        gtpath = os.path.join(ground_truth_dir, fname)
        if not os.path.exists(gtpath):
            raise FileNotFoundError(
                f"No matching ground-truth for '{fname}' - expected '{gtpath}'"
            )

        meas = load_spherical_csv(mpath)
        gt = load_spherical_csv(gtpath)

        if meas.cartesian.shape[0] != gt.cartesian.shape[0]:
            raise ValueError(
                f"Length mismatch in '{fname}': meas={meas.cartesian.shape[0]}, "
                f"gt={gt.cartesian.shape[0]}"
            )
        assert_matching_time(meas.time, gt.time, mpath, gtpath)

        pairs.append(
            (
                os.path.splitext(fname)[0],
                meas.time,
                meas.cartesian,
                gt.cartesian,
                meas.spherical,
                gt.spherical,
            )
        )
    return pairs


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
    print(
        f"[evaluate] Checkpoint loaded epoch={ckpt['epoch']} "
        f"train_loss={ckpt['loss']:.6f}"
    )
    return model


def _run_inference(
    model: KFFLSTMModel,
    meas_cart_np: np.ndarray,
    meas_sph_np: np.ndarray,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    meas = torch.tensor(meas_cart_np, dtype=torch.float32)
    meas_sph = torch.tensor(meas_sph_np, dtype=torch.float32)
    seq_mean = meas.mean(dim=0)
    seq_std = meas.std(dim=0).clamp(min=1e-3)
    meas_norm = ((meas - seq_mean) / seq_std).to(device)
    feature_tensor = torch.cat([meas, meas_sph], dim=-1)
    feature_mean = feature_tensor.mean(dim=0)
    feature_std = feature_tensor.std(dim=0).clamp(min=1e-3)
    model.set_normalization_stats(
        seq_mean.unsqueeze(0).to(device),
        seq_std.unsqueeze(0).to(device),
        feature_mean.unsqueeze(0).to(device),
        feature_std.unsqueeze(0).to(device),
    )

    init_steps = min(5, meas_norm.shape[0])
    pos0 = meas_norm[:1].clone()
    if init_steps > 1:
        vel0 = (meas_norm[1:init_steps] - meas_norm[: init_steps - 1]).mean(dim=0, keepdim=True) / model.kf.dt
    else:
        vel0 = torch.zeros_like(pos0)
    if init_steps > 2:
        acc0 = (
            meas_norm[2:init_steps]
            - 2.0 * meas_norm[1 : init_steps - 1]
            + meas_norm[: init_steps - 2]
        ).mean(dim=0, keepdim=True) / (model.kf.dt ** 2)
    else:
        acc0 = torch.zeros_like(pos0)
    x0_init = torch.cat([pos0, vel0, acc0], dim=-1).to(device)
    model.reset_sequence(x0_init)

    prior_out = []
    est_out = []
    with torch.no_grad():
        for t in range(meas_norm.shape[0]):
            z_cart = meas_norm[t : t + 1]
            z_sph = meas_sph[t : t + 1].to(device)
            x_upd, _p_upd, x_prior, *_ = model.forward_step(z_cart, z_sph)
            prior_out.append(x_prior[:, :3].squeeze(0).cpu())
            est_out.append(x_upd[:, :3].squeeze(0).cpu())

    prior_norm = torch.stack(prior_out)
    est_norm = torch.stack(est_out)
    return (
        (prior_norm * seq_std + seq_mean).numpy(),
        (est_norm * seq_std + seq_mean).numpy(),
    )


def _metrics(
    prior_cart: np.ndarray,
    est_cart: np.ndarray,
    gt_cart: np.ndarray,
    est_sph: np.ndarray,
    gt_sph: np.ndarray,
) -> Dict[str, float]:
    prior_err = prior_cart - gt_cart
    cart_err = est_cart - gt_cart
    euc = np.linalg.norm(cart_err, axis=-1)

    range_err = est_sph[:, 0] - gt_sph[:, 0]
    azm_err = circular_diff_rad(est_sph[:, 1], gt_sph[:, 1])
    elv_err = est_sph[:, 2] - gt_sph[:, 2]
    radar_err = np.stack([range_err, azm_err, elv_err], axis=-1)
    lag_x = cross_correlation_lag_samples(gt_cart[:, 0], est_cart[:, 0])
    lag_y = cross_correlation_lag_samples(gt_cart[:, 1], est_cart[:, 1])
    lag_z = cross_correlation_lag_samples(gt_cart[:, 2], est_cart[:, 2])
    lag_samples_max = float(max(abs(lag_x), abs(lag_y), abs(lag_z)))

    return {
        "Prior_Cartesian_RMSE": float(math.sqrt(np.mean(np.sum(prior_err**2, axis=-1)))),
        "Cartesian_RMSE": float(math.sqrt(np.mean(np.sum(cart_err**2, axis=-1)))),
        "Overall_RMSE": float(math.sqrt(np.mean(np.sum(radar_err**2, axis=-1)))),
        "Range_RMSE": float(math.sqrt(np.mean(range_err**2))),
        "Azm_RMSE": float(math.sqrt(np.mean(azm_err**2))),
        "Elv_RMSE": float(math.sqrt(np.mean(elv_err**2))),
        "lag_x": float(lag_x),
        "lag_y": float(lag_y),
        "lag_z": float(lag_z),
        "Lag_samples_max": lag_samples_max,
        "Mean_Euclidean": float(np.mean(euc)),
        "Max_Euclidean": float(np.max(euc)),
        "Final_Euclidean": float(euc[-1]),
    }


def _print_metrics(stem: str, m: Dict[str, float]) -> None:
    sep = "-" * 54
    print(f"\n  {sep}")
    print(f"  Sequence : {stem}")
    print(f"  {sep}")

    for gname, keys in [
        ("RMSE", ["Prior_Cartesian_RMSE", "Overall_RMSE", "Range_RMSE", "Azm_RMSE", "Elv_RMSE"]),
        ("Lag (samples)", ["Lag_samples_max", "lag_x", "lag_y", "lag_z"]),
        ("Euclidean", ["Cartesian_RMSE", "Mean_Euclidean", "Max_Euclidean", "Final_Euclidean"]),
    ]:
        print(f"  {gname}")
        for key in keys:
            if "lag" in key.lower():
                print(f"    {key:<22s}: {m[key]:.0f}")
            else:
                print(f"    {key:<22s}: {m[key]:.6f}")


_C = {"gt": "#2ecc71", "meas": "#e74c3c", "est": "#3498db"}
_DARK_BG = "rgb(12, 12, 22)"
_SCENE_BG = "rgb(18, 18, 35)"
_AXIS_BG = "rgb(25, 25, 45)"
_GRID = "rgba(100,100,130,0.5)"
_FONT = dict(color="white", family="monospace")


def _scene(ref: np.ndarray, pad: float = 5.0) -> dict:
    return dict(
        bgcolor=_SCENE_BG,
        xaxis=dict(
            title="X",
            backgroundcolor=_AXIS_BG,
            gridcolor=_GRID,
            range=[ref[:, 0].min() - pad, ref[:, 0].max() + pad],
        ),
        yaxis=dict(
            title="Y",
            backgroundcolor=_AXIS_BG,
            gridcolor=_GRID,
            range=[ref[:, 1].min() - pad, ref[:, 1].max() + pad],
        ),
        zaxis=dict(
            title="Z",
            backgroundcolor=_AXIS_BG,
            gridcolor=_GRID,
            range=[ref[:, 2].min() - pad, ref[:, 2].max() + pad],
        ),
    )


def _base_layout(title: str, ref: np.ndarray, height: int = 750) -> dict:
    return dict(
        title=dict(text=title, font=dict(size=16, color="white"), x=0.5),
        scene=_scene(ref),
        paper_bgcolor=_DARK_BG,
        font=_FONT,
        legend=dict(
            bgcolor="rgba(0,0,0,0.4)", bordercolor="rgba(255,255,255,0.15)", borderwidth=1
        ),
        margin=dict(l=0, r=0, b=0, t=50),
        height=height,
    )


def _fig_3d_comparison(stem: str, gt: np.ndarray, meas: np.ndarray, est: np.ndarray) -> "go.Figure":
    fig = go.Figure(layout=_base_layout(f"KFFLSTM - 3D Trajectory: {stem}", gt))
    fig.add_trace(
        go.Scatter3d(
            x=gt[:, 0],
            y=gt[:, 1],
            z=gt[:, 2],
            mode="lines",
            name="Ground Truth",
            line=dict(color=_C["gt"], width=4),
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=meas[:, 0],
            y=meas[:, 1],
            z=meas[:, 2],
            mode="lines+markers",
            name="Radar Measurements",
            line=dict(color=_C["meas"], width=1),
            marker=dict(color=_C["meas"], size=2, opacity=0.4),
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=est[:, 0],
            y=est[:, 1],
            z=est[:, 2],
            mode="lines",
            name="KFFLSTM Estimate",
            line=dict(color=_C["est"], width=3),
        )
    )
    return fig


def _fig_3d_animated(
    stem: str,
    time_axis: np.ndarray,
    gt: np.ndarray,
    est: np.ndarray,
    frame_step: int = 5,
) -> "go.Figure":
    total = len(gt)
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
                        x=gt[:end, 0],
                        y=gt[:end, 1],
                        z=gt[:end, 2],
                        mode="lines",
                        name="Ground Truth",
                        line=dict(color=_C["gt"], width=4),
                    ),
                    go.Scatter3d(
                        x=est[:end, 0],
                        y=est[:end, 1],
                        z=est[:end, 2],
                        mode="lines",
                        name="KFFLSTM Estimate",
                        line=dict(color=_C["est"], width=3),
                    ),
                    go.Scatter3d(
                        x=[gt[end - 1, 0]],
                        y=[gt[end - 1, 1]],
                        z=[gt[end - 1, 2]],
                        mode="markers",
                        showlegend=False,
                        marker=dict(color=_C["gt"], size=7),
                    ),
                    go.Scatter3d(
                        x=[est[end - 1, 0]],
                        y=[est[end - 1, 1]],
                        z=[est[end - 1, 2]],
                        mode="markers",
                        showlegend=False,
                        marker=dict(color=_C["est"], size=7, symbol="diamond"),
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

    layout = go.Layout(**_base_layout(f"KFFLSTM - Animated: {stem}", gt, height=800))
    layout.update(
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
                        args=[
                            None,
                            {
                                "frame": {"duration": 40, "redraw": True},
                                "fromcurrent": True,
                                "transition": {"duration": 0},
                            },
                        ],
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
        margin=dict(l=0, r=0, b=100, t=50),
    )

    init = min(frame_step, total)
    return go.Figure(
        data=[
            go.Scatter3d(
                x=gt[:init, 0], y=gt[:init, 1], z=gt[:init, 2], mode="lines", name="Ground Truth", line=dict(color=_C["gt"], width=4)
            ),
            go.Scatter3d(
                x=est[:init, 0], y=est[:init, 1], z=est[:init, 2], mode="lines", name="KFFLSTM Estimate", line=dict(color=_C["est"], width=3)
            ),
        ],
        layout=layout,
        frames=frames,
    )


def _fig_error(
    stem: str,
    time_axis: np.ndarray,
    gt_cart: np.ndarray,
    est_cart: np.ndarray,
    gt_sph: np.ndarray,
    est_sph: np.ndarray,
) -> "go.Figure":
    range_err = np.abs(est_sph[:, 0] - gt_sph[:, 0])
    azm_err = np.abs(circular_diff_rad(est_sph[:, 1], gt_sph[:, 1]))
    elv_err = np.abs(est_sph[:, 2] - gt_sph[:, 2])
    euc = np.linalg.norm(est_cart - gt_cart, axis=-1)

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=["| Range Error |", "| Azimuth Error |", "| Elevation Error |", "Euclidean Distance"],
        shared_xaxes=True,
        horizontal_spacing=0.08,
        vertical_spacing=0.14,
    )

    for vals, row, col, color in [
        (range_err, 1, 1, "#e67e22"),
        (azm_err, 1, 2, "#9b59b6"),
        (elv_err, 2, 1, "#1abc9c"),
        (euc, 2, 2, "#e74c3c"),
    ]:
        fig.add_trace(
            go.Scatter(x=time_axis, y=vals, mode="lines", line=dict(color=color, width=1.4), showlegend=False),
            row=row,
            col=col,
        )

    fig.update_layout(
        title=dict(text=f"KFFLSTM - Per-Axis Error: {stem}", font=dict(size=15, color="white"), x=0.5),
        paper_bgcolor=_DARK_BG,
        plot_bgcolor="rgb(22,22,38)",
        font=_FONT,
        height=520,
        margin=dict(l=55, r=20, t=60, b=50),
    )
    fig.update_xaxes(gridcolor=_GRID, zerolinecolor=_GRID, title_text="Time (s)")
    fig.update_yaxes(gridcolor=_GRID, zerolinecolor=_GRID, title_text="units")
    return fig


def _fig_all_sequences(results: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]) -> "go.Figure":
    palette_gt = ["#2ecc71", "#27ae60", "#1abc9c", "#16a085"]
    palette_est = ["#3498db", "#2980b9", "#8e44ad", "#2c3e50"]
    all_gt = np.concatenate([r[1] for r in results], axis=0)

    fig = go.Figure(layout=_base_layout("KFFLSTM - All Sequences Overview", all_gt, height=800))
    for i, (stem, gt, meas, est) in enumerate(results):
        fig.add_trace(
            go.Scatter3d(
                x=gt[:, 0], y=gt[:, 1], z=gt[:, 2], mode="lines", name=f"GT - {stem}", line=dict(color=palette_gt[i % len(palette_gt)], width=3)
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=meas[:, 0],
                y=meas[:, 1],
                z=meas[:, 2],
                mode="lines+markers",
                name=f"Meas - {stem}",
                line=dict(color=_C["meas"], width=1),
                marker=dict(color=_C["meas"], size=2, opacity=0.3),
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=est[:, 0], y=est[:, 1], z=est[:, 2], mode="lines", name=f"KF - {stem}", line=dict(color=palette_est[i % len(palette_est)], width=2)
            )
        )
    return fig


def _emit(fig: "go.Figure", path: str, show: bool, save: bool) -> None:
    if save:
        fig.write_html(path, include_plotlyjs="cdn")
        print(f"[evaluate] Saved -> {path}")
    if show:
        fig.show()


def _evaluate(cfg: dict) -> None:
    device = torch.device(cfg["device"])
    os.makedirs(cfg["output_dir"], exist_ok=True)

    model = _load_model(cfg["checkpoint_dir"], device)
    pairs = _load_all_pairs(cfg["measurements_dir"], cfg["ground_truth_dir"])

    print(f"\n[evaluate] {len(pairs)} sequence(s) found")
    print("=" * 54)
    print("  KFFLSTM - Evaluation")
    print("  Smoothing: OFF (raw model output)")
    print("=" * 54)

    all_metrics: List[Dict[str, float]] = []
    results = []

    for stem, time_axis, meas_cart, gt_cart, meas_sph, gt_sph in pairs:
        print(f"\n[evaluate] Running: {stem}  ({len(meas_cart)} steps) ...")
        prior_cart, est_cart = _run_inference(model, meas_cart, meas_sph, device)
        est_sph = cartesian_to_spherical(est_cart[:, 0], est_cart[:, 1], est_cart[:, 2])

        metrics = _metrics(prior_cart, est_cart, gt_cart, est_sph, gt_sph)
        all_metrics.append(metrics)
        results.append((stem, time_axis, gt_cart, meas_cart, est_cart, gt_sph, est_sph))
        _print_metrics(stem, metrics)

    if len(all_metrics) > 1:
        sep = "=" * 54
        print(f"\n  {sep}")
        print(f"  AGGREGATE  ({len(pairs)} sequences)")
        print(f"  {sep}")
        for key in [
            "Overall_RMSE",
            "Cartesian_RMSE",
            "Prior_Cartesian_RMSE",
            "Range_RMSE",
            "Azm_RMSE",
            "Elv_RMSE",
            "Lag_samples_max",
            "Mean_Euclidean",
            "Max_Euclidean",
            "Final_Euclidean",
        ]:
            avg = sum(m[key] for m in all_metrics) / len(all_metrics)
            if "lag" in key.lower():
                print(f"    {key:<22s}: {avg:.2f}")
            else:
                print(f"    {key:<22s}: {avg:.6f}")
        lag_pass = all(m["Lag_samples_max"] <= 1.0 for m in all_metrics)
        print(f"    {'Lag<=1 samples':<22s}: {'PASS' if lag_pass else 'FAIL'}")
        print(sep)

    if not PLOTLY_OK:
        print("\n[evaluate] Skipping graphs - plotly not installed.")
        return

    print("\n[evaluate] Generating Plotly graphs ...")
    show = cfg["show_in_browser"]
    save = cfg["save_html"]
    out = cfg["output_dir"]

    for stem, time_axis, gt_cart, meas_cart, est_cart, gt_sph, est_sph in results:
        _emit(_fig_3d_comparison(stem, gt_cart, meas_cart, est_cart), os.path.join(out, f"{stem}_3d_comparison.html"), show, save)
        _emit(_fig_3d_animated(stem, time_axis, gt_cart, est_cart, cfg["animation_step"]), os.path.join(out, f"{stem}_3d_animated.html"), show, save)
        _emit(_fig_error(stem, time_axis, gt_cart, est_cart, gt_sph, est_sph), os.path.join(out, f"{stem}_error.html"), show, save)

    if len(results) > 1:
        all_payload = [
            (stem, gt_cart, meas_cart, est_cart)
            for stem, _time_axis, gt_cart, meas_cart, est_cart, _gt_sph, _est_sph in results
        ]
        _emit(_fig_all_sequences(all_payload), os.path.join(out, "all_sequences_3d.html"), show, save)

    print("\n[evaluate] Done.")


if __name__ == "__main__":
    _evaluate(CONFIG)
