"""
train.py
--------
Run once to train the KFFLSTM model on a folder of trajectory CSV files.

The input CSVs contain only:
    time, range, azimuth, elevation

The backend computes Cartesian x, y, z from those spherical measurements and
the model is trained using normalized 6D features:
    [x, y, z, range, azimuth, elevation]
"""

import glob
import math
import os
import random
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.nn.utils.rnn import pad_sequence

from kalman_filter import DifferentiableKalmanFilter
from lstm_modules import LSTMAModule, LSTMQModule, LSTMRModule, cartesian_to_spherical_torch
from radar_io import assert_matching_time, load_spherical_csv


CONFIG = {
    "measurements_dir": "Data/Train/Measurements",
    "ground_truth_dir": "Data/Train/Ground_Truth",
    "checkpoint_dir": "Results/checkpoints",
    "state_dim": 9,
    "lstm_A_hidden": 256,
    "lstm_A_layers": 2,
    "lstm_Q_hidden": 128,
    "lstm_Q_layers": 1,
    "lstm_R_hidden": 64,
    "lstm_R_layers": 1,
    "dt": 1.0,
    "num_epochs": 50,
    "learning_rate": 1e-4,
    "weight_decay": 1e-5,
    "batch_size": 32,
    "tbptt_chunk_size": 50,
    "max_seq_len": 2000,
    "grad_clip": 1.0,
    "pred_loss_weight": 1.5,
    "vel_loss_weight": 0.3,
    "acc_loss_weight": 0.1,
    "r_reg_weight": 0.5,
    "r_noise_floor": 0.05,
    "early_stop_patience": 30,
    "print_every": 1,
    "seed": 42,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "use_amp": True,
}


def _setup_device(cfg: dict) -> torch.device:
    device = torch.device(cfg["device"])
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[train] GPU        : {name}  ({vram:.1f} GB VRAM)")
    return device


def _load_csv(path: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    seq = load_spherical_csv(path)
    return (
        torch.tensor(seq.cartesian, dtype=torch.float32),
        torch.tensor(seq.spherical, dtype=torch.float32),
        torch.tensor(seq.time, dtype=torch.float32),
    )


def load_all_pairs(mdir: str, gdir: str) -> List[Dict[str, torch.Tensor]]:
    files = sorted(glob.glob(os.path.join(mdir, "*.csv")))
    if not files:
        raise FileNotFoundError(f"No CSVs in '{mdir}'")

    pairs: List[Dict[str, torch.Tensor]] = []
    for mpath in files:
        fname = os.path.basename(mpath)
        gtpath = os.path.join(gdir, fname)
        if not os.path.exists(gtpath):
            raise FileNotFoundError(f"No ground-truth for '{fname}'")

        meas_cart, meas_sph, meas_time = _load_csv(mpath)
        gt_cart, _gt_sph, gt_time = _load_csv(gtpath)

        if meas_cart.shape[0] != gt_cart.shape[0]:
            raise ValueError(f"Length mismatch in '{fname}'")
        assert_matching_time(meas_time.numpy(), gt_time.numpy(), mpath, gtpath)

        pairs.append(
            {
                "meas_cart": meas_cart,
                "meas_sph": meas_sph,
                "gt_cart": gt_cart,
            }
        )

    lengths = [pair["meas_cart"].shape[0] for pair in pairs]
    print(
        f"[data] {len(pairs)} sequences | "
        f"len: min={min(lengths)} max={max(lengths)} mean={sum(lengths)//len(lengths)}"
    )
    return pairs


def make_batches(
    pairs: List[Dict[str, torch.Tensor]],
    batch_size: int,
    max_seq_len: int = 2000,
    shuffle: bool = True,
) -> List[Tuple[torch.Tensor, ...]]:
    """
    Returns tuples of:
        meas_cart_padded : (T_max, B, 3) normalized Cartesian measurements
        meas_sph_padded  : (T_max, B, 3) raw spherical measurements
        gt_cart_padded   : (T_max, B, 3) normalized Cartesian ground truth
        mask             : (T_max, B)    True for real steps
        cart_mean        : (B, 3)
        cart_std         : (B, 3)
        feature_mean     : (B, 6)
        feature_std      : (B, 6)
    """

    clipped = []
    for pair in pairs:
        meas_cart = pair["meas_cart_norm"]
        meas_sph = pair["meas_sph"]
        gt_cart = pair["gt_cart_norm"]
        if meas_cart.shape[0] > max_seq_len:
            start = random.randint(0, meas_cart.shape[0] - max_seq_len)
            meas_cart = meas_cart[start : start + max_seq_len]
            meas_sph = meas_sph[start : start + max_seq_len]
            gt_cart = gt_cart[start : start + max_seq_len]
        clipped.append(
            {
                "meas_cart_norm": meas_cart,
                "meas_sph": meas_sph,
                "gt_cart_norm": gt_cart,
                "cart_mean": pair["cart_mean"],
                "cart_std": pair["cart_std"],
                "feature_mean": pair["feature_mean"],
                "feature_std": pair["feature_std"],
            }
        )

    clipped.sort(key=lambda x: x["meas_cart_norm"].shape[0])

    bucket = batch_size * 8
    buckets = [list(range(i, min(i + bucket, len(clipped)))) for i in range(0, len(clipped), bucket)]
    if shuffle:
        random.shuffle(buckets)
        for bucket_indices in buckets:
            random.shuffle(bucket_indices)
    idx = [i for bucket_indices in buckets for i in bucket_indices]

    batches = []
    for start in range(0, len(idx), batch_size):
        batch_idx = idx[start : start + batch_size]
        items = [clipped[i] for i in batch_idx]
        meas_cart_list = [item["meas_cart_norm"] for item in items]
        meas_sph_list = [item["meas_sph"] for item in items]
        gt_cart_list = [item["gt_cart_norm"] for item in items]
        lengths = torch.tensor([item.shape[0] for item in meas_cart_list])

        meas_cart_pad = pad_sequence(meas_cart_list, batch_first=False, padding_value=0.0)
        meas_sph_pad = pad_sequence(meas_sph_list, batch_first=False, padding_value=0.0)
        gt_cart_pad = pad_sequence(gt_cart_list, batch_first=False, padding_value=0.0)

        t_max = meas_cart_pad.shape[0]
        mask = torch.arange(t_max).unsqueeze(1) < lengths.unsqueeze(0)

        batches.append(
            (
                meas_cart_pad,
                meas_sph_pad,
                gt_cart_pad,
                mask,
                torch.stack([item["cart_mean"] for item in items]),
                torch.stack([item["cart_std"] for item in items]),
                torch.stack([item["feature_mean"] for item in items]),
                torch.stack([item["feature_std"] for item in items]),
            )
        )

    return batches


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
        self._cart_mean = None
        self._cart_std = None
        self._feature_mean = None
        self._feature_std = None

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

    def reset_batch(self, x0: torch.Tensor):
        self.lstm_A.reset_hidden()
        self.lstm_Q.reset_hidden()
        self.lstm_R.reset_hidden()
        self.kf.reset(x0)

    def detach_tbptt(self):
        self.lstm_A.detach_hidden()
        self.lstm_Q.detach_hidden()
        self.lstm_R.detach_hidden()
        self.kf.detach_state()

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
        x_6d = self._state_to_feature_input(self.kf.x)
        A = self.lstm_A(x_6d)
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
        x_prior_6d = self._state_to_feature_input(x_prior_tmp)
        Q = self.lstm_Q(x_prior_6d)
        z_6d = self._measurement_to_feature_input(z_cart_norm, z_sph_raw)
        R = self.lstm_R(z_6d)
        return (*self.kf(z_cart_norm, A, Q, R), R)


def _train(cfg: dict) -> None:
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    device = _setup_device(cfg)
    use_amp = cfg["use_amp"] and (device.type == "cuda")
    os.makedirs(cfg["checkpoint_dir"], exist_ok=True)

    raw_pairs = load_all_pairs(cfg["measurements_dir"], cfg["ground_truth_dir"])
    num_seqs = len(raw_pairs)

    norm_stats = []
    all_pairs = []
    for pair in raw_pairs:
        meas_cart = pair["meas_cart"]
        meas_sph = pair["meas_sph"]
        gt_cart = pair["gt_cart"]

        cart_mean = meas_cart.mean(dim=0)
        cart_std = meas_cart.std(dim=0).clamp(min=1e-3)
        feature_tensor = torch.cat([meas_cart, meas_sph], dim=-1)
        feature_mean = feature_tensor.mean(dim=0)
        feature_std = feature_tensor.std(dim=0).clamp(min=1e-3)

        all_pairs.append(
            {
                "meas_cart_norm": (meas_cart - cart_mean) / cart_std,
                "meas_sph": meas_sph,
                "gt_cart_norm": (gt_cart - cart_mean) / cart_std,
                "cart_mean": cart_mean,
                "cart_std": cart_std,
                "feature_mean": feature_mean,
                "feature_std": feature_std,
            }
        )
        norm_stats.append(
            {
                "cart_mean": cart_mean.tolist(),
                "cart_std": cart_std.tolist(),
                "feature_mean": feature_mean.tolist(),
                "feature_std": feature_std.tolist(),
            }
        )

    print(f"[train] Per-sequence normalization applied to {len(all_pairs)} sequences")

    model = KFFLSTMModel(
        state_dim=cfg["state_dim"],
        lstm_A_hidden=cfg["lstm_A_hidden"],
        lstm_A_layers=cfg["lstm_A_layers"],
        lstm_Q_hidden=cfg["lstm_Q_hidden"],
        lstm_Q_layers=cfg["lstm_Q_layers"],
        lstm_R_hidden=cfg["lstm_R_hidden"],
        lstm_R_layers=cfg["lstm_R_layers"],
        dt=cfg["dt"],
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[train] Sequences  : {num_seqs}")
    print(f"[train] Parameters : {n_params:,}")
    print(f"[train] Batch size : {cfg['batch_size']}")
    print(f"[train] Chunk size : {cfg['tbptt_chunk_size']}")
    print(f"[train] Pred w     : {cfg.get('pred_loss_weight', 0.6)}")
    print(f"[train] Vel w      : {cfg.get('vel_loss_weight', 0.2)}")
    print(f"[train] Acc w      : {cfg.get('acc_loss_weight', 0.1)}")
    print(f"[train] AMP        : {use_amp}")
    print(f"[train] Epochs     : {cfg['num_epochs']}  (early-stop patience={cfg['early_stop_patience']})\n")

    optimizer = optim.Adam(
        model.parameters(),
        lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
    )
    warmup = optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.1,
        end_factor=1.0,
        total_iters=3,
    )
    cosine = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(cfg["num_epochs"] - 3, 1),
        eta_min=cfg["learning_rate"] * 0.01,
    )
    scheduler = optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[3],
    )
    scaler = GradScaler("cuda", enabled=use_amp)
    loss_fn = nn.MSELoss()

    best_loss = float("inf")
    no_improve = 0
    loss_history: List[float] = []
    wall_start = time.time()

    print("[train] Starting\n")

    for epoch in range(1, cfg["num_epochs"] + 1):
        t0 = time.time()
        model.train()
        epoch_loss = 0.0
        n_steps = 0

        batches = make_batches(all_pairs, cfg["batch_size"], cfg["max_seq_len"], shuffle=True)

        for (
            meas_cart_pad,
            meas_sph_pad,
            gt_pad,
            mask,
            cart_mean,
            cart_std,
            feature_mean,
            feature_std,
        ) in batches:
            meas_cart_pad = meas_cart_pad.to(device)
            meas_sph_pad = meas_sph_pad.to(device)
            gt_pad = gt_pad.to(device)
            mask = mask.to(device)
            cart_mean = cart_mean.to(device)
            cart_std = cart_std.to(device)
            feature_mean = feature_mean.to(device)
            feature_std = feature_std.to(device)
            t_max, _batch, _ = meas_cart_pad.shape

            model.set_normalization_stats(cart_mean, cart_std, feature_mean, feature_std)

            init_steps = min(5, t_max)
            pos0 = meas_cart_pad[0].clone()
            if init_steps > 1:
                vel0 = (meas_cart_pad[1:init_steps] - meas_cart_pad[: init_steps - 1]).mean(dim=0) / model.kf.dt
            else:
                vel0 = torch.zeros_like(pos0)
            if init_steps > 2:
                acc0 = (
                    meas_cart_pad[2:init_steps]
                    - 2.0 * meas_cart_pad[1 : init_steps - 1]
                    + meas_cart_pad[: init_steps - 2]
                ).mean(dim=0) / (model.kf.dt ** 2)
            else:
                acc0 = torch.zeros_like(pos0)
            x0 = torch.cat([pos0, vel0, acc0], dim=-1)
            model.reset_batch(x0)

            chunk_size = cfg["tbptt_chunk_size"]
            for t_start in range(0, t_max, chunk_size):
                t_end = min(t_start + chunk_size, t_max)
                c_meas_cart = meas_cart_pad[t_start:t_end]
                c_meas_sph = meas_sph_pad[t_start:t_end]
                c_gt = gt_pad[t_start:t_end]
                c_mask = mask[t_start:t_end]

                if not c_mask.any():
                    continue

                optimizer.zero_grad(set_to_none=True)

                with autocast("cuda", enabled=use_amp):
                    preds = []
                    priors = []
                    last_r_mat = None
                    for t_idx in range(t_end - t_start):
                        z_cart = c_meas_cart[t_idx]
                        z_sph = c_meas_sph[t_idx]
                        step_mask = c_mask[t_idx]
                        x_upd, _, x_prior, *_extra = model.forward_step(z_cart, z_sph)
                        last_r_mat = _extra[-1]
                        if not step_mask.all():
                            pad_idx = (~step_mask).nonzero(as_tuple=True)[0]
                            model.kf.x = model.kf.x.clone()
                            model.kf.x[pad_idx, :3] = z_cart[pad_idx].to(model.kf.x.dtype)
                            model.kf.x[pad_idx, 3:] = 0.0
                            if model.kf.last_pos is not None:
                                model.kf.last_pos = model.kf.last_pos.clone()
                                model.kf.last_pos[pad_idx] = z_cart[pad_idx].to(model.kf.last_pos.dtype)
                            if model.kf.last_vel is not None:
                                model.kf.last_vel = model.kf.last_vel.clone()
                                model.kf.last_vel[pad_idx] = 0.0
                        preds.append(x_upd[:, :3])
                        priors.append(x_prior[:, :3])

                    preds = torch.stack(preds, dim=0)
                    priors = torch.stack(priors, dim=0)

                    valid = c_mask.unsqueeze(-1).expand_as(preds)
                    mse_loss = loss_fn(preds[valid], c_gt[valid])

                    prior_valid = c_mask.unsqueeze(-1).expand_as(priors)
                    pred_loss = loss_fn(priors[prior_valid], c_gt[prior_valid])
                    mse_loss = mse_loss + cfg.get("pred_loss_weight", 0.6) * pred_loss

                    if preds.shape[0] > 1:
                        vel_mask = c_mask[1:] & c_mask[:-1]
                        if vel_mask.any():
                            pred_vel = preds[1:] - preds[:-1]
                            gt_vel = c_gt[1:] - c_gt[:-1]
                            vel_valid = vel_mask.unsqueeze(-1).expand_as(pred_vel)
                            vel_loss = loss_fn(pred_vel[vel_valid], gt_vel[vel_valid])
                            mse_loss = mse_loss + cfg.get("vel_loss_weight", 0.2) * vel_loss

                    if preds.shape[0] > 2:
                        acc_mask = c_mask[2:] & c_mask[1:-1] & c_mask[:-2]
                        if acc_mask.any():
                            pred_acc = preds[2:] - 2.0 * preds[1:-1] + preds[:-2]
                            gt_acc = c_gt[2:] - 2.0 * c_gt[1:-1] + c_gt[:-2]
                            acc_valid = acc_mask.unsqueeze(-1).expand_as(pred_acc)
                            acc_loss = loss_fn(pred_acc[acc_valid], gt_acc[acc_valid])
                            mse_loss = mse_loss + cfg.get("acc_loss_weight", 0.1) * acc_loss

                    rw = cfg["r_reg_weight"]
                    if rw > 0.0:
                        r_diag = last_r_mat.diagonal(dim1=-2, dim2=-1).float()
                        noise_floor = cfg["r_noise_floor"]
                        r_reg = torch.clamp(noise_floor - r_diag, min=0.0).pow(2).mean()
                        loss = mse_loss + rw * r_reg
                    else:
                        loss = mse_loss

                if not torch.isfinite(loss):
                    model.detach_tbptt()
                    continue

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
                scaler.step(optimizer)
                scaler.update()

                model.detach_tbptt()
                epoch_loss += loss.item()
                n_steps += 1

        scheduler.step()

        avg_loss = epoch_loss / max(n_steps, 1)
        loss_history.append(avg_loss)

        epoch_t = time.time() - t0
        remaining = epoch_t * (cfg["num_epochs"] - epoch)
        total_gnorm = math.sqrt(
            sum(p.grad.data.norm(2).item() ** 2 for p in model.parameters() if p.grad is not None)
        ) if any(p.grad is not None for p in model.parameters()) else 0.0

        print(
            f"  Epoch [{epoch:3d}/{cfg['num_epochs']}]  "
            f"Loss: {avg_loss:.6f}  "
            f"LR: {optimizer.param_groups[0]['lr']:.2e}  "
            f"GradNorm: {total_gnorm:.2f}  "
            f"{epoch_t:.1f}s/ep  "
            f"ETA: {remaining/60:.1f} min"
        )

        if avg_loss < best_loss:
            best_loss = avg_loss
            no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": best_loss,
                    "config": {
                        "state_dim": cfg["state_dim"],
                        "lstm_A_hidden": cfg["lstm_A_hidden"],
                        "lstm_A_layers": cfg["lstm_A_layers"],
                        "lstm_Q_hidden": cfg["lstm_Q_hidden"],
                        "lstm_Q_layers": cfg["lstm_Q_layers"],
                        "lstm_R_hidden": cfg["lstm_R_hidden"],
                        "lstm_R_layers": cfg["lstm_R_layers"],
                        "dt": cfg["dt"],
                        "model_version": "kinematic_9d_structured_A_rad",
                    },
                    "norm_stats": norm_stats,
                },
                os.path.join(cfg["checkpoint_dir"], "best_model.pt"),
            )
        else:
            no_improve += 1
            if no_improve >= cfg["early_stop_patience"]:
                print(f"\n[train] Early stop - no improvement for {cfg['early_stop_patience']} epochs")
                break

    total_min = (time.time() - wall_start) / 60.0
    print(f"\n[train] Done in {total_min:.1f} min  |  Best loss: {best_loss:.6f}")
    print(f"[train] Checkpoint -> {os.path.join(cfg['checkpoint_dir'], 'best_model.pt')}")

    try:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(9, 4))
        plt.plot(loss_history, linewidth=1.5, color="#3498db")
        plt.xlabel("Epoch")
        plt.ylabel("Avg MSE Loss")
        plt.title("KFFLSTM - Training Loss")
        plt.tight_layout()
        plot_path = os.path.join(cfg["checkpoint_dir"], "train_loss.png")
        plt.savefig(plot_path, dpi=120)
        plt.close()
        print(f"[train] Loss curve -> {plot_path}")
    except ImportError:
        pass


if __name__ == "__main__":
    _train(CONFIG)
