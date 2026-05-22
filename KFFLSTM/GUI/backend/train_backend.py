from __future__ import annotations

import importlib.util
import os
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from typing import Dict


@dataclass
class TrainResult:
    best_model_path: str
    timestamp_model_path: str
    checkpoint_dir: str


def _load_train_module(source_root: str):
    train_path = os.path.join(source_root, "train.py")
    if source_root not in sys.path:
        sys.path.insert(0, source_root)
    spec = importlib.util.spec_from_file_location("kfflstm_train_module", train_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load train module from '{train_path}'")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def train_kfflstm(
    source_code_dir: str,
    measurement_dir: str,
    gt_dir: str,
    train_params: Dict,
) -> TrainResult:
    source_code_dir = os.path.abspath(source_code_dir)
    measurement_dir = os.path.abspath(measurement_dir)
    gt_dir = os.path.abspath(gt_dir)
    if not os.path.isdir(measurement_dir):
        raise NotADirectoryError(f"Measurement folder not found: '{measurement_dir}'")
    if not os.path.isdir(gt_dir):
        raise NotADirectoryError(f"Ground truth folder not found: '{gt_dir}'")

    project_root = os.path.abspath(os.path.join(source_code_dir, os.pardir))
    checkpoint_dir = os.path.join(project_root, "Results", "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    train_module = _load_train_module(source_code_dir)
    cfg = dict(train_module.CONFIG)
    cfg["measurements_dir"] = measurement_dir
    cfg["ground_truth_dir"] = gt_dir
    cfg["checkpoint_dir"] = checkpoint_dir

    for key in [
        "num_epochs",
        "learning_rate",
        "batch_size",
        "tbptt_chunk_size",
        "early_stop_patience",
    ]:
        if key in train_params:
            cfg[key] = train_params[key]

    train_module._train(cfg)

    best_path = os.path.join(checkpoint_dir, "best_model.pt")
    if not os.path.exists(best_path):
        raise FileNotFoundError("Training finished but best_model.pt was not found.")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ts_path = os.path.join(checkpoint_dir, f"kfflstm_{ts}.pt")
    shutil.copy2(best_path, ts_path)

    return TrainResult(
        best_model_path=best_path,
        timestamp_model_path=ts_path,
        checkpoint_dir=checkpoint_dir,
    )
