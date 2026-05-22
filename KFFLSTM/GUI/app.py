from __future__ import annotations

import os
import sys

import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QSizePolicy,
    QSpinBox,
    QDoubleSpinBox,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

from backend.plots import (
    render_azm_elv,
    render_azm_time,
    render_elv_time,
    render_ppi,
    render_range_time,
)
from backend.workers import InferenceWorker, TrainWorker


def resource_path(relative_path: str = "") -> str:
    """Resolve files bundled by PyInstaller or located beside this script."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        base_path = sys._MEIPASS
    else:
        base_path = os.path.abspath(os.path.dirname(__file__))
    return os.path.join(base_path, relative_path)


class PathRow(QWidget):
    def __init__(self, title: str, file_mode: bool = True, filter_str: str = "All Files (*)"):
        super().__init__()
        self.file_mode = file_mode
        self.filter_str = filter_str
        self.path = ""

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        self.label = QLabel(title)
        self.label.setMinimumWidth(150)
        root.addWidget(self.label)

        self.edit = QLineEdit()
        self.edit.setReadOnly(True)
        root.addWidget(self.edit, 1)

        browse = QPushButton("Browse")
        clear = QPushButton("Clear")
        browse.clicked.connect(self._browse)
        clear.clicked.connect(self._clear)
        root.addWidget(browse)
        root.addWidget(clear)

    def _browse(self):
        if self.file_mode:
            path, _ = QFileDialog.getOpenFileName(self, "Select File", "", self.filter_str)
        else:
            path = QFileDialog.getExistingDirectory(self, "Select Folder")
        if path:
            self.set_path(path)

    def _clear(self):
        self.path = ""
        self.edit.clear()

    def set_path(self, path: str):
        self.path = path
        self.edit.setText(path)


class PlotWidget(QWidget):
    def __init__(self):
        super().__init__()
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self.figure = Figure(figsize=(5, 4), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        self.toolbar = NavigationToolbar(self.canvas, self)
        self.toolbar.setObjectName("plotToolbar")
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        root.addWidget(self.toolbar)
        root.addWidget(self.canvas)

        self._scroll_cid = None
        self._hover_cid = None
        self._hover_annotation = None

    def render(self, renderer, payload: dict):
        interaction = renderer(self.figure, payload)
        self._configure_interaction(interaction)
        self.canvas.draw_idle()

    def _configure_interaction(self, interaction: dict | None):
        self._disconnect_interaction()
        if not interaction:
            return

        ax = interaction.get("ax")
        if ax is None:
            return

        self._connect_scroll(ax, interaction.get("is_polar", False))
        hover_mode = interaction.get("hover_mode")
        if hover_mode == "ppi":
            self._connect_ppi_hover(
                ax,
                interaction.get("scatter_map", {}),
                interaction.get("time", []),
                interaction.get("range_map", {}),
                interaction.get("azimuth_map", {}),
                interaction.get("labels", {}),
            )
        elif hover_mode == "xy":
            self._connect_xy_hover(
                ax,
                interaction.get("scatter_map", {}),
                interaction.get("x_map", {}),
                interaction.get("y_map", {}),
                interaction.get("labels", {}),
                interaction.get("x_label", "x"),
                interaction.get("y_label", "y"),
            )

    def _disconnect_interaction(self):
        if self._scroll_cid is not None:
            self.canvas.mpl_disconnect(self._scroll_cid)
            self._scroll_cid = None
        if self._hover_cid is not None:
            self.canvas.mpl_disconnect(self._hover_cid)
            self._hover_cid = None
        if self._hover_annotation is not None:
            try:
                self._hover_annotation.remove()
            except Exception:
                pass
            self._hover_annotation = None

    def _connect_scroll(self, ax, is_polar: bool):
        def on_scroll(event):
            if event.inaxes != ax:
                return

            base_scale = 1.15
            scale = (1 / base_scale) if event.button == "up" else base_scale

            if is_polar:
                rmin, rmax = ax.get_ylim()
                r_center = event.ydata if event.ydata is not None else (rmin + rmax) / 2.0
                new_rmin = max(0.0, r_center - (r_center - rmin) * scale)
                new_rmax = r_center + (rmax - r_center) * scale
                if new_rmax > new_rmin:
                    ax.set_ylim(new_rmin, new_rmax)
            else:
                x_min, x_max = ax.get_xlim()
                y_min, y_max = ax.get_ylim()
                x_center = event.xdata if event.xdata is not None else (x_min + x_max) / 2.0
                y_center = event.ydata if event.ydata is not None else (y_min + y_max) / 2.0

                new_xmin = x_center - (x_center - x_min) * scale
                new_xmax = x_center + (x_max - x_center) * scale
                new_ymin = y_center - (y_center - y_min) * scale
                new_ymax = y_center + (y_max - y_center) * scale

                if new_xmax > new_xmin and new_ymax > new_ymin:
                    ax.set_xlim(new_xmin, new_xmax)
                    ax.set_ylim(new_ymin, new_ymax)

            self.canvas.draw_idle()

        self._scroll_cid = self.canvas.mpl_connect("scroll_event", on_scroll)

    def _make_annotation(self, ax):
        annot = ax.annotate(
            "",
            xy=(0, 0),
            xytext=(12, 12),
            textcoords="offset points",
            bbox=dict(boxstyle="round,pad=0.35", fc="#fff7cc", ec="#d6b656", alpha=0.98),
            arrowprops=dict(arrowstyle="->", color="#b58900"),
        )
        annot.set_visible(False)
        self._hover_annotation = annot
        return annot

    def _connect_xy_hover(self, ax, scatter_map, x_map, y_map, labels, x_label: str, y_label: str):
        valid_scatter_map = {key: scatter for key, scatter in scatter_map.items() if scatter is not None}
        if not valid_scatter_map:
            return

        annot = self._make_annotation(ax)

        def on_move(event):
            if event.inaxes != ax:
                if annot.get_visible():
                    annot.set_visible(False)
                    self.canvas.draw_idle()
                return

            for key, scatter in valid_scatter_map.items():
                contains, info = scatter.contains(event)
                if not contains:
                    continue

                indices = info.get("ind", [])
                if len(indices) == 0:
                    continue

                idx = int(indices[0])
                offsets = scatter.get_offsets()
                if idx >= len(offsets):
                    continue

                x_plot, y_plot = offsets[idx]
                x_vals = np.asarray(x_map.get(key, []), dtype=float)
                y_vals = np.asarray(y_map.get(key, []), dtype=float)
                x_val = float(x_vals[idx]) if idx < len(x_vals) else float(x_plot)
                y_val = float(y_vals[idx]) if idx < len(y_vals) else float(y_plot)

                label = labels.get(key, {}).get("label", key)
                annot.xy = (float(x_plot), float(y_plot))
                annot.set_text(f"{label}\n{x_label}={x_val:.3f}\n{y_label}={y_val:.3f}")
                annot.set_visible(True)
                self.canvas.draw_idle()
                return

            if annot.get_visible():
                annot.set_visible(False)
                self.canvas.draw_idle()

        self._hover_cid = self.canvas.mpl_connect("motion_notify_event", on_move)

    def _connect_ppi_hover(self, ax, scatter_map, time_vals, range_map, azimuth_map, labels):
        valid_scatter_map = {key: scatter for key, scatter in scatter_map.items() if scatter is not None}
        if not valid_scatter_map:
            return

        annot = self._make_annotation(ax)
        t = np.asarray(time_vals, dtype=float)

        def on_move(event):
            if event.inaxes != ax:
                if annot.get_visible():
                    annot.set_visible(False)
                    self.canvas.draw_idle()
                return

            for key, scatter in valid_scatter_map.items():
                contains, info = scatter.contains(event)
                if not contains:
                    continue

                indices = info.get("ind", [])
                if len(indices) == 0:
                    continue

                idx = int(indices[0])
                offsets = scatter.get_offsets()
                if idx >= len(offsets):
                    continue

                theta_val, radius_val = offsets[idx]
                range_vals = np.asarray(range_map.get(key, []), dtype=float)
                azimuth_vals = np.asarray(azimuth_map.get(key, []), dtype=float)
                time_text = float(t[idx]) if idx < len(t) else float(idx)
                range_text = float(range_vals[idx]) if idx < len(range_vals) else float(radius_val)
                azimuth_text = float(azimuth_vals[idx]) if idx < len(azimuth_vals) else float(theta_val)

                label = labels.get(key, {}).get("label", key)
                annot.xy = (float(theta_val), float(radius_val))
                annot.set_text(
                    f"{label}\nTime={time_text:.3f}\nRange={range_text:.3f}\nAzimuth={azimuth_text:.6f} rad"
                )
                annot.set_visible(True)
                self.canvas.draw_idle()
                return

            if annot.get_visible():
                annot.set_visible(False)
                self.canvas.draw_idle()

        self._hover_cid = self.canvas.mpl_connect("motion_notify_event", on_move)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Trajectory Tracker")
        self.resize(1280, 820)

        self.gui_root = resource_path()
        if getattr(sys, "frozen", False):
            self.project_root = self.gui_root
            self.source_code_dir = resource_path("Source_Code")
        else:
            self.project_root = os.path.abspath(os.path.join(self.gui_root, os.pardir))
            self.source_code_dir = os.path.join(self.project_root, "Source_Code")

        self.infer_worker = None
        self.train_worker = None
        self.last_payload = None

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        top_switch = QHBoxLayout()
        self.imm_btn = QPushButton("IMM")
        self.kfflstm_btn = QPushButton("KFFLSTM")
        self.imm_btn.setCheckable(True)
        self.kfflstm_btn.setCheckable(True)
        self.imm_btn.setProperty("modeSwitch", "true")
        self.kfflstm_btn.setProperty("modeSwitch", "true")
        self.kfflstm_btn.setChecked(True)
        self.imm_btn.clicked.connect(lambda: self._switch_mode(0))
        self.kfflstm_btn.clicked.connect(lambda: self._switch_mode(1))
        top_switch.addWidget(self.imm_btn)
        top_switch.addWidget(self.kfflstm_btn)
        top_switch.addStretch()
        root.addLayout(top_switch)

        content = QWidget()
        content_layout = QHBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(8)

        left = QWidget()
        left.setMinimumWidth(380)
        left.setMaximumWidth(430)
        self.left_layout = QVBoxLayout(left)
        self.left_layout.setSpacing(8)
        self.left_layout.addWidget(self._build_data_imports_group())

        self.control_stack = QStackedWidget()
        self.control_stack.addWidget(self._build_imm_controls())
        self.control_stack.addWidget(self._build_kfflstm_controls())
        self.control_stack.setCurrentIndex(1)
        self.left_layout.addWidget(self.control_stack)
        self.left_layout.addStretch()

        content_layout.addWidget(left)
        content_layout.addWidget(self._build_right_panel(), 1)
        root.addWidget(content, 1)

        self.status_lbl = QLabel("Ready")
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)
        root.addWidget(self.status_lbl)
        root.addWidget(self.progress)

        self._load_styles()

    def _load_styles(self):
        qss_path = os.path.join(self.gui_root, "style.qss")
        if os.path.exists(qss_path):
            with open(qss_path, "r", encoding="utf-8") as f:
                self.setStyleSheet(f.read())

    def _switch_mode(self, idx: int):
        self.control_stack.setCurrentIndex(idx)
        self.imm_btn.setChecked(idx == 0)
        self.kfflstm_btn.setChecked(idx == 1)
        self.run_btn.setText("Run IMM (Dummy)" if idx == 0 else "Run KFFLSTM")

    def _build_data_imports_group(self):
        data_group = QGroupBox("DATA IMPORTS")
        dg = QVBoxLayout(data_group)
        self.meas_csv_row = PathRow("Measurement CSV", file_mode=True, filter_str="CSV Files (*.csv)")
        self.gt_csv_row = PathRow("Ground Truth CSV (Optional)", file_mode=True, filter_str="CSV Files (*.csv)")
        dg.addWidget(self.meas_csv_row)
        dg.addWidget(self.gt_csv_row)

        return data_group

    def _build_imm_controls(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        imm_model_group = QGroupBox("MODEL SELECTION")
        imm_grid = QGridLayout(imm_model_group)

        imm_grid.addWidget(QLabel("CV Models"), 0, 0)
        self.imm_cv_spin = QSpinBox()
        self.imm_cv_spin.setRange(0, 99)
        self.imm_cv_spin.setValue(1)
        imm_grid.addWidget(self.imm_cv_spin, 0, 1)

        imm_grid.addWidget(QLabel("C Models"), 1, 0)
        self.imm_c_spin = QSpinBox()
        self.imm_c_spin.setRange(0, 99)
        self.imm_c_spin.setValue(1)
        imm_grid.addWidget(self.imm_c_spin, 1, 1)

        imm_grid.addWidget(QLabel("CT Models"), 2, 0)
        self.imm_ct_spin = QSpinBox()
        self.imm_ct_spin.setRange(0, 99)
        self.imm_ct_spin.setValue(1)
        imm_grid.addWidget(self.imm_ct_spin, 2, 1)

        layout.addWidget(imm_model_group)

        for title in [
            "Q-Multiplier",
            "Measurement Error",
            "Initial Filter Weight",
            "Switching Probability",
        ]:
            layout.addWidget(QPushButton(title))

        layout.addStretch()
        return page

    def _build_kfflstm_controls(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        model_group = QGroupBox("MODEL SELECTION")
        mg = QVBoxLayout(model_group)
        self.model_row = PathRow("Model selection", file_mode=True, filter_str="PyTorch Model (*.pt)")
        mg.addWidget(self.model_row)
        layout.addWidget(model_group)

        self.run_btn = QPushButton("Run KFFLSTM")
        self.run_btn.setProperty("role", "primary")
        self.run_btn.clicked.connect(self._run_inference)
        layout.addWidget(self.run_btn)

        train_group = QGroupBox("TRAIN MODEL")
        tg = QVBoxLayout(train_group)
        self.train_meas_row = PathRow("Measurement Data Folder", file_mode=False)
        self.train_gt_row = PathRow("Ground Truth Folder", file_mode=False)
        tg.addWidget(self.train_meas_row)
        tg.addWidget(self.train_gt_row)

        hp = QGridLayout()
        hp.addWidget(QLabel("Epochs"), 0, 0)
        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 2000)
        self.epochs_spin.setValue(50)
        hp.addWidget(self.epochs_spin, 0, 1)

        hp.addWidget(QLabel("Learning Rate"), 1, 0)
        self.lr_spin = QDoubleSpinBox()
        self.lr_spin.setDecimals(6)
        self.lr_spin.setRange(0.000001, 1.0)
        self.lr_spin.setSingleStep(0.00001)
        self.lr_spin.setValue(0.0001)
        hp.addWidget(self.lr_spin, 1, 1)

        hp.addWidget(QLabel("Batch Size"), 2, 0)
        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 2048)
        self.batch_spin.setValue(32)
        hp.addWidget(self.batch_spin, 2, 1)

        hp.addWidget(QLabel("Chunk Size"), 3, 0)
        self.chunk_spin = QSpinBox()
        self.chunk_spin.setRange(1, 10000)
        self.chunk_spin.setValue(50)
        hp.addWidget(self.chunk_spin, 3, 1)

        hp.addWidget(QLabel("Early Stop Patience"), 4, 0)
        self.patience_spin = QSpinBox()
        self.patience_spin.setRange(1, 2000)
        self.patience_spin.setValue(30)
        hp.addWidget(self.patience_spin, 4, 1)

        tg.addLayout(hp)

        self.train_btn = QPushButton("Train Model")
        self.train_btn.setProperty("role", "primary")
        self.train_btn.clicked.connect(self._train_model)
        tg.addWidget(self.train_btn)
        layout.addWidget(train_group)
        layout.addStretch()
        return page

    def _build_right_panel(self):
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setSpacing(8)

        self.plot_tabs = QTabWidget()
        self.ppi_plot = PlotWidget()
        self.range_plot = PlotWidget()
        self.azm_elv_plot = PlotWidget()
        self.azm_time_plot = PlotWidget()
        self.elv_time_plot = PlotWidget()

        self.plot_tabs.addTab(self.ppi_plot, "PPI")
        self.plot_tabs.addTab(self.range_plot, "Range Vs Time")
        self.plot_tabs.addTab(self.azm_elv_plot, "Azm vs Elv")
        self.plot_tabs.addTab(self.azm_time_plot, "Azm vs Time")
        self.plot_tabs.addTab(self.elv_time_plot, "Elv vs Time")
        rl.addWidget(self.plot_tabs, 1)

        result_box = QGroupBox("Result")
        rg = QGridLayout(result_box)
        self.overall_lbl = QLabel("-")
        self.step_time_lbl = QLabel("-")
        self.range_lbl = QLabel("-")
        self.azm_lbl = QLabel("-")
        self.elv_lbl = QLabel("-")
        #self.lag_lbl = QLabel("-")
        #self.smoothing_lbl = QLabel("OFF (raw model output)")
        rg.addWidget(QLabel("Overall RMSE (IMM)"), 0, 0)
        rg.addWidget(self.overall_lbl, 0, 1)
        rg.addWidget(QLabel("Prediction Time / Step"), 4, 0)
        rg.addWidget(self.step_time_lbl, 4, 1)
        rg.addWidget(QLabel("Range RMSE"), 1, 0)
        rg.addWidget(self.range_lbl, 1, 1)
        rg.addWidget(QLabel("Azm RMSE (rad)"), 2, 0)
        rg.addWidget(self.azm_lbl, 2, 1)
        rg.addWidget(QLabel("Elv RMSE (rad)"), 3, 0)
        rg.addWidget(self.elv_lbl, 3, 1)
        #rg.addWidget(QLabel("Lag Max (samples)"), 4, 0)
        #rg.addWidget(self.lag_lbl, 4, 1)
        #rg.addWidget(QLabel("Smoothing"), 5, 0)
        #rg.addWidget(self.smoothing_lbl, 5, 1)
        rl.addWidget(result_box)

        return right

    def _set_busy(self, busy: bool, message: str):
        self.run_btn.setEnabled(not busy)
        self.train_btn.setEnabled(not busy)
        self.progress.setVisible(busy)
        self.status_lbl.setText(message)

    def _run_inference(self):
        if self.control_stack.currentIndex() == 0:
            self.status_lbl.setText("IMM dummy mode selected. No backend is connected.")
            QMessageBox.information(
                self,
                "IMM Dummy Mode",
                "This IMM panel is frontend-only. No backend actions are connected.",
            )
            return

        model_path = self.model_row.path
        meas_path = self.meas_csv_row.path
        gt_path = self.gt_csv_row.path or None

        if not model_path:
            QMessageBox.warning(self, "Missing", "Select model .pt file")
            return
        if not meas_path:
            QMessageBox.warning(self, "Missing", "Select measurement CSV")
            return

        self._set_busy(True, "Starting inference...")
        self.infer_worker = InferenceWorker(model_path, meas_path, gt_path)
        self.infer_worker.progress.connect(self.status_lbl.setText)
        self.infer_worker.finished.connect(self._on_inference_done)
        self.infer_worker.error.connect(self._on_worker_error)
        self.infer_worker.start()

    def _train_model(self):
        meas_dir = self.train_meas_row.path
        gt_dir = self.train_gt_row.path
        if not meas_dir:
            QMessageBox.warning(self, "Missing", "Select training measurement folder")
            return
        if not gt_dir:
            QMessageBox.warning(self, "Missing", "Select training ground truth folder")
            return

        params = {
            "num_epochs": int(self.epochs_spin.value()),
            "learning_rate": float(self.lr_spin.value()),
            "batch_size": int(self.batch_spin.value()),
            "tbptt_chunk_size": int(self.chunk_spin.value()),
            "early_stop_patience": int(self.patience_spin.value()),
        }

        self._set_busy(True, "Starting training...")
        self.train_worker = TrainWorker(self.source_code_dir, meas_dir, gt_dir, params)
        self.train_worker.progress.connect(self.status_lbl.setText)
        self.train_worker.finished.connect(self._on_train_done)
        self.train_worker.error.connect(self._on_worker_error)
        self.train_worker.start()

    def _on_train_done(self, payload: dict):
        self._set_busy(False, "Training finished")
        self.model_row.set_path(payload["best_model_path"])
        QMessageBox.information(
            self,
            "Training Complete",
            "Model training completed successfully.\n"
            f"Best model: {payload['best_model_path']}\n"
            f"Timestamp copy: {payload['timestamp_model_path']}",
        )

    def _on_inference_done(self, payload: dict):
        self._set_busy(False, "Inference completed")
        self.last_payload = payload

        self.ppi_plot.render(render_ppi, payload)
        self.range_plot.render(render_range_time, payload)
        self.azm_elv_plot.render(render_azm_elv, payload)
        self.azm_time_plot.render(render_azm_time, payload)
        self.elv_time_plot.render(render_elv_time, payload)

        metrics = payload.get("metrics")

        #Runnign Time per step is total time divided by number of steps, but ensure we don't divide by zero if time array is missing or empty.
        n_steps = max(len(payload.get("time", [])), 1)
        step_time_ms = 1000.0 * float(payload["elapsed_s"]) / n_steps
        self.step_time_lbl.setText(f"{step_time_ms:.3f} ms")
        if metrics:
            self.overall_lbl.setText(f"{metrics['Overall_RMSE']:.4f}")
            self.range_lbl.setText(f"{metrics['Range_RMSE']:.4f}")
            self.azm_lbl.setText(f"{metrics['Azm_RMSE']:.4f}")
            self.elv_lbl.setText(f"{metrics['Elv_RMSE']:.4f}")
            #lag_val = metrics.get("Lag_samples_max")
            #self.lag_lbl.setText(f"{lag_val:.0f}" if lag_val is not None else "N/A")
        else:
            self.overall_lbl.setText("N/A")
            self.range_lbl.setText("N/A")
            self.azm_lbl.setText("N/A")
            self.elv_lbl.setText("N/A")
            #self.lag_lbl.setText("N/A")

        self.status_lbl.setText(
            f"Inference complete in {payload['elapsed_s']:.3f}s ({len(payload['time'])} steps)"
        )

    def _on_worker_error(self, tb: str):
        self._set_busy(False, "Error")
        QMessageBox.critical(self, "Error", tb[-3000:])


def main():
    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 10))
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
