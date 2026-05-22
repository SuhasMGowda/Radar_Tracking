"""
PyQt5 GUI for KFFLSTM (migrated to spherical CSV schema).

Expected CSV columns:
    time, range, azimuth, elevation
"""

import os
import sys
import time
import traceback
from typing import Optional

import numpy as np
import plotly.graph_objects as go
import torch
from PyQt5.QtCore import Qt, QThread, QUrl, pyqtSignal
from PyQt5.QtWebEngineWidgets import QWebEngineView
from PyQt5.QtWidgets import (
    QApplication,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from kalman_filter import DifferentiableKalmanFilter
from lstm_modules import LSTMAModule, LSTMQModule, LSTMRModule, cartesian_to_spherical_torch
from radar_io import (
    assert_matching_time,
    cartesian_to_spherical,
    circular_diff_rad,
    load_spherical_csv,
)


class Model(torch.nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        sd = cfg["state_dim"]
        self.state_dim = sd
        self.lstm_A = LSTMAModule(sd, cfg["lstm_A_hidden"], cfg["lstm_A_layers"], dt=cfg["dt"])
        self.lstm_Q = LSTMQModule(sd, cfg["lstm_Q_hidden"], cfg["lstm_Q_layers"])
        self.lstm_R = LSTMRModule(3, cfg["lstm_R_hidden"], cfg["lstm_R_layers"])
        self.kf = DifferentiableKalmanFilter(sd, cfg["dt"])
        self._cart_mean = None
        self._cart_std = None
        self._feature_mean = None
        self._feature_std = None

    def set_normalization_stats(self, cart_mean, cart_std, feature_mean, feature_std):
        self._cart_mean = cart_mean
        self._cart_std = cart_std
        self._feature_mean = feature_mean
        self._feature_std = feature_std

    def reset_sequence(self, x0):
        self.lstm_A.reset_hidden()
        self.lstm_Q.reset_hidden()
        self.lstm_R.reset_hidden()
        self.kf.reset(x0)

    def _state_to_feature_input(self, x_state_or_cart_norm):
        x_cart_norm = x_state_or_cart_norm[:, :3]
        x_cart = x_cart_norm * self._cart_std + self._cart_mean
        x_sph = cartesian_to_spherical_torch(x_cart)
        x_6d = torch.cat([x_cart, x_sph], dim=-1)
        return (x_6d - self._feature_mean) / self._feature_std

    def _measurement_to_feature_input(self, z_cart_norm, z_sph_raw):
        z_cart = z_cart_norm * self._cart_std + self._cart_mean
        z_6d = torch.cat([z_cart, z_sph_raw], dim=-1)
        return (z_6d - self._feature_mean) / self._feature_std

    def forward_step(self, z_cart_norm, z_sph_raw):
        A = self.lstm_A(self._state_to_feature_input(self.kf.x))
        xt, _ = self.kf.predict(
            A,
            torch.zeros(z_cart_norm.shape[0], self.state_dim, self.state_dim, device=z_cart_norm.device, dtype=z_cart_norm.dtype),
        )
        Q = self.lstm_Q(self._state_to_feature_input(xt))
        R = self.lstm_R(self._measurement_to_feature_input(z_cart_norm, z_sph_raw))
        return self.kf(z_cart_norm, A, Q, R)


class InferenceWorker(QThread):
    progress = pyqtSignal(str)
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, checkpoint_dir: str, measurement_csv: str, gt_csv: Optional[str]):
        super().__init__()
        self.checkpoint_dir = checkpoint_dir
        self.measurement_csv = measurement_csv
        self.gt_csv = gt_csv

    def run(self):
        try:
            self.progress.emit("Loading model...")
            ckpt_path = os.path.join(self.checkpoint_dir, "best_model.pt")
            if not os.path.exists(ckpt_path):
                raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            ckpt = torch.load(ckpt_path, map_location=device)
            cfg = ckpt["config"]
            if cfg.get("state_dim") != 9 or cfg.get("model_version") != "kinematic_9d_structured_A_rad":
                raise ValueError(
                    "This checkpoint was not trained with the radians-only 9D kinematic model. "
                    "Retrain KFFLSTM after converting azimuth/elevation CSV values to radians."
                )
            model = Model(cfg)
            model.load_state_dict(ckpt["model_state_dict"])
            model.to(device).eval()

            self.progress.emit("Loading CSV data...")
            meas_seq = load_spherical_csv(self.measurement_csv)
            gt_seq = load_spherical_csv(self.gt_csv) if self.gt_csv else None
            if gt_seq is not None:
                assert_matching_time(meas_seq.time, gt_seq.time, self.measurement_csv, self.gt_csv)

            self.progress.emit("Running inference...")
            t0 = time.perf_counter()
            est_cart = self._infer(model, meas_seq.cartesian, meas_seq.spherical, device)
            elapsed = time.perf_counter() - t0
            est_sph = cartesian_to_spherical(est_cart[:, 0], est_cart[:, 1], est_cart[:, 2])

            payload = {
                "time": meas_seq.time,
                "meas_cart": meas_seq.cartesian,
                "meas_sph": meas_seq.spherical,
                "est_cart": est_cart,
                "est_sph": est_sph,
                "gt_cart": gt_seq.cartesian if gt_seq is not None else None,
                "gt_sph": gt_seq.spherical if gt_seq is not None else None,
                "elapsed": elapsed,
            }
            if gt_seq is not None:
                payload["metrics"] = self._metrics(est_cart, gt_seq.cartesian, est_sph, gt_seq.spherical)

            self.progress.emit("Done")
            self.finished.emit(payload)
        except Exception:
            self.error.emit(traceback.format_exc())

    @staticmethod
    def _infer(model, meas_np: np.ndarray, meas_sph_np: np.ndarray, device):
        meas = torch.tensor(meas_np, dtype=torch.float32)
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

        init_steps = min(5, len(meas_norm))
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
        x0 = torch.cat([pos0, vel0, acc0], dim=-1)
        model.reset_sequence(x0)
        out = []
        with torch.no_grad():
            for idx in range(meas_norm.shape[0]):
                x_upd, *_ = model.forward_step(meas_norm[idx : idx + 1], meas_sph[idx : idx + 1].to(device))
                out.append(x_upd[:, :3].squeeze(0).cpu())

        est_norm = torch.stack(out)
        return (est_norm * seq_std + seq_mean).numpy()

    @staticmethod
    def _metrics(est_cart, gt_cart, est_sph, gt_sph):
        cart_err = est_cart - gt_cart
        euc = np.linalg.norm(cart_err, axis=-1)
        range_err = est_sph[:, 0] - gt_sph[:, 0]
        azm_err = circular_diff_rad(est_sph[:, 1], gt_sph[:, 1])
        elv_err = est_sph[:, 2] - gt_sph[:, 2]
        radar_err = np.stack([range_err, azm_err, elv_err], axis=-1)

        return {
            "Cartesian_RMSE": float(np.sqrt(np.mean(np.sum(cart_err**2, axis=-1)))),
            "Overall_RMSE": float(np.sqrt(np.mean(np.sum(radar_err**2, axis=-1)))),
            "Range_RMSE": float(np.sqrt(np.mean(range_err**2))),
            "Azm_RMSE": float(np.sqrt(np.mean(azm_err**2))),
            "Elv_RMSE": float(np.sqrt(np.mean(elv_err**2))),
            "Mean_Euclidean": float(np.mean(euc)),
        }


def _line_figure(time_axis, y_true, y_meas, y_est, name):
    fig = go.Figure()
    if y_true is not None:
        fig.add_trace(go.Scatter(x=time_axis, y=y_true, mode="lines", name=f"GT {name}"))
    if y_meas is not None:
        fig.add_trace(go.Scatter(x=time_axis, y=y_meas, mode="markers", name=f"Meas {name}", marker=dict(size=4)))
    fig.add_trace(go.Scatter(x=time_axis, y=y_est, mode="lines", name=f"Est {name}"))
    fig.update_layout(template="plotly_dark", margin=dict(l=30, r=20, t=35, b=30), xaxis_title="Time (s)")
    return fig


def build_html(payload: dict) -> str:
    t = payload["time"]
    meas_cart = payload["meas_cart"]
    est_cart = payload["est_cart"]
    gt_cart = payload.get("gt_cart")
    meas_sph = payload["meas_sph"]
    est_sph = payload["est_sph"]
    gt_sph = payload.get("gt_sph")

    fig = go.Figure()
    if gt_cart is not None:
        fig.add_trace(
            go.Scatter3d(
                x=gt_cart[:, 0], y=gt_cart[:, 1], z=gt_cart[:, 2], mode="lines", name="Ground Truth", line=dict(width=4)
            )
        )
    fig.add_trace(
        go.Scatter3d(
            x=meas_cart[:, 0],
            y=meas_cart[:, 1],
            z=meas_cart[:, 2],
            mode="markers",
            name="Measurements",
            marker=dict(size=2, opacity=0.45),
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=est_cart[:, 0], y=est_cart[:, 1], z=est_cart[:, 2], mode="lines", name="KFFLSTM Estimate", line=dict(width=4)
        )
    )
    fig.update_layout(template="plotly_dark", margin=dict(l=0, r=0, t=30, b=0))

    range_fig = _line_figure(t, gt_sph[:, 0] if gt_sph is not None else None, meas_sph[:, 0], est_sph[:, 0], "Range")
    azm_fig = _line_figure(t, gt_sph[:, 1] if gt_sph is not None else None, meas_sph[:, 1], est_sph[:, 1], "Azimuth")
    elv_fig = _line_figure(t, gt_sph[:, 2] if gt_sph is not None else None, meas_sph[:, 2], est_sph[:, 2], "Elevation")

    html = "<html><body style='margin:0;background:#111;'>"
    html += fig.to_html(include_plotlyjs="cdn", full_html=False)
    html += range_fig.to_html(include_plotlyjs=False, full_html=False)
    html += azm_fig.to_html(include_plotlyjs=False, full_html=False)
    html += elv_fig.to_html(include_plotlyjs=False, full_html=False)
    html += "</body></html>"
    return html


class FileRow(QWidget):
    def __init__(self, title: str, choose_file: bool = True):
        super().__init__()
        self.path: Optional[str] = None
        self.choose_file = choose_file

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(QLabel(title))
        self.text = QLineEdit()
        self.text.setReadOnly(True)
        root.addWidget(self.text, 1)

        browse = QPushButton("Browse")
        clear = QPushButton("Clear")
        browse.clicked.connect(self._browse)
        clear.clicked.connect(self._clear)
        root.addWidget(browse)
        root.addWidget(clear)

    def _browse(self):
        if self.choose_file:
            path, _ = QFileDialog.getOpenFileName(self, "Select CSV", "", "CSV Files (*.csv)")
        else:
            path = QFileDialog.getExistingDirectory(self, "Select Folder")
        if path:
            self.path = path
            self.text.setText(path)

    def _clear(self):
        self.path = None
        self.text.clear()


class ModePanel(QWidget):
    def __init__(self, evaluation: bool):
        super().__init__()
        self.evaluation = evaluation
        self.payload = None

        root = QVBoxLayout(self)

        inputs = QGroupBox("Inputs")
        il = QVBoxLayout(inputs)
        self.meas_row = FileRow("Measurement CSV")
        il.addWidget(self.meas_row)
        self.gt_row = FileRow("Ground Truth CSV") if evaluation else None
        if self.gt_row:
            il.addWidget(self.gt_row)

        ck = QHBoxLayout()
        ck.addWidget(QLabel("Checkpoint Dir"))
        self.ck_edit = QLineEdit("Results/checkpoints")
        ck.addWidget(self.ck_edit)
        ck_btn = QPushButton("Browse")
        ck_btn.clicked.connect(self._browse_ck)
        ck.addWidget(ck_btn)
        il.addLayout(ck)

        self.run_btn = QPushButton("Run")
        self.run_btn.clicked.connect(self._run)
        self.status = QLabel("")
        self.prog = QProgressBar()
        self.prog.setRange(0, 0)
        self.prog.setVisible(False)
        il.addWidget(self.run_btn)
        il.addWidget(self.status)
        il.addWidget(self.prog)
        root.addWidget(inputs)

        self.web = QWebEngineView()
        root.addWidget(self.web, 1)

        metrics = QGroupBox("Results")
        grid = QGridLayout(metrics)
        self.metric_labels = {}
        keys = ["Overall_RMSE", "Range_RMSE", "Azm_RMSE", "Elv_RMSE"]
        for idx, key in enumerate(keys):
            grid.addWidget(QLabel(key.replace("_", " ")), idx, 0)
            lbl = QLabel("-")
            self.metric_labels[key] = lbl
            grid.addWidget(lbl, idx, 1)
        root.addWidget(metrics)

    def _browse_ck(self):
        path = QFileDialog.getExistingDirectory(self, "Checkpoint Directory")
        if path:
            self.ck_edit.setText(path)

    def _run(self):
        if not self.meas_row.path:
            QMessageBox.warning(self, "Missing", "Select measurement CSV")
            return
        gt_path = self.gt_row.path if self.gt_row else None
        if self.evaluation and not gt_path:
            QMessageBox.warning(self, "Missing", "Select ground truth CSV")
            return

        self.run_btn.setEnabled(False)
        self.prog.setVisible(True)
        self.status.setText("Starting...")

        self.worker = InferenceWorker(self.ck_edit.text(), self.meas_row.path, gt_path)
        self.worker.progress.connect(self.status.setText)
        self.worker.finished.connect(self._done)
        self.worker.error.connect(self._err)
        self.worker.start()

    def _done(self, payload: dict):
        self.payload = payload
        self.run_btn.setEnabled(True)
        self.prog.setVisible(False)

        html = build_html(payload)
        self.web.setHtml(html, QUrl("about:blank"))

        if "metrics" in payload:
            for key, value in payload["metrics"].items():
                if key in self.metric_labels:
                    self.metric_labels[key].setText(f"{value:.4f}")
        self.status.setText(f"Done ({payload['elapsed']:.3f}s)")

    def _err(self, tb: str):
        self.run_btn.setEnabled(True)
        self.prog.setVisible(False)
        self.status.setText("Error")
        QMessageBox.critical(self, "Error", tb[-3000:])


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("KFFLSTM Trajectory Tracker")
        self.resize(1300, 850)

        tabs = QTabWidget()
        tabs.addTab(ModePanel(evaluation=True), "Evaluation")
        tabs.addTab(ModePanel(evaluation=False), "Prediction")
        self.setCentralWidget(tabs)


def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
