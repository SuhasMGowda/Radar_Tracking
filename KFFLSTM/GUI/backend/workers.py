from __future__ import annotations

import traceback

from PySide6.QtCore import QThread, Signal

from .model_backend import run_kfflstm_inference
from .train_backend import train_kfflstm


class InferenceWorker(QThread):
    progress = Signal(str)
    finished = Signal(dict)
    error = Signal(str)

    def __init__(self, model_pt: str, measurement_csv: str, gt_csv: str | None):
        super().__init__()
        self.model_pt = model_pt
        self.measurement_csv = measurement_csv
        self.gt_csv = gt_csv

    def run(self):
        try:
            self.progress.emit("Loading files and model...")
            result = run_kfflstm_inference(self.model_pt, self.measurement_csv, self.gt_csv)
            payload = {
                "time": result.time,
                "meas_sph": result.meas_sph,
                "prior_sph": result.prior_sph,
                "est_sph": result.est_sph,
                "meas_cart": result.meas_cart,
                "prior_cart": result.prior_cart,
                "est_cart": result.est_cart,
                "gt_sph": result.gt_sph,
                "gt_cart": result.gt_cart,
                "elapsed_s": result.elapsed_s,
                "metrics": result.metrics,
            }
            self.progress.emit("Inference complete")
            self.finished.emit(payload)
        except Exception:
            self.error.emit(traceback.format_exc())


class TrainWorker(QThread):
    progress = Signal(str)
    finished = Signal(dict)
    error = Signal(str)

    def __init__(
        self,
        source_code_dir: str,
        measurement_dir: str,
        gt_dir: str,
        train_params: dict,
    ):
        super().__init__()
        self.source_code_dir = source_code_dir
        self.measurement_dir = measurement_dir
        self.gt_dir = gt_dir
        self.train_params = train_params

    def run(self):
        try:
            self.progress.emit("Starting training...")
            res = train_kfflstm(
                source_code_dir=self.source_code_dir,
                measurement_dir=self.measurement_dir,
                gt_dir=self.gt_dir,
                train_params=self.train_params,
            )
            self.progress.emit("Training complete")
            self.finished.emit(
                {
                    "best_model_path": res.best_model_path,
                    "timestamp_model_path": res.timestamp_model_path,
                    "checkpoint_dir": res.checkpoint_dir,
                }
            )
        except Exception:
            self.error.emit(traceback.format_exc())
