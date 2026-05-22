from __future__ import annotations

import numpy as np


SERIES_STYLE = {
    "meas": {"label": "Measurement", "color": "#d62728", "size": 12, "alpha": 0.45},
    "gt": {"label": "Ground Truth", "color": "#2ca02c", "size": 14, "alpha": 0.70},
    "est": {"label": "Final Estimate (x-update)", "color": "#1f77b4", "size": 18, "alpha": 0.85},
    "prior": {"label": "Prediction (x-prior)", "color": "#f1c40f", "size": 16, "alpha": 0.80},
}


def _clear_figure(fig, polar: bool = False):
    fig.clear()
    fig.patch.set_facecolor("#f8fbff")
    ax = fig.add_subplot(111, polar=polar)
    ax.set_facecolor("#ffffff")
    return ax


def _scatter(ax, x, y, *, color: str, size: float, alpha: float, label: str):
    return ax.scatter(x, y, s=size, c=color, alpha=alpha, label=label, edgecolors="none")


def _style_axes(ax, *, grid_alpha: float = 0.20):
    ax.grid(True, color="#cbd5e1", alpha=grid_alpha, linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_color("#cbd5e1")
    ax.tick_params(colors="#334155")
    ax.title.set_color("#0f172a")
    ax.xaxis.label.set_color("#334155")
    ax.yaxis.label.set_color("#334155")


def _style_legend(ax):
    legend = ax.legend(loc="best", frameon=True, borderpad=0.6)
    if legend is not None:
        frame = legend.get_frame()
        frame.set_facecolor("#ffffff")
        frame.set_edgecolor("#d7e3f6")
        frame.set_alpha(0.96)


def _series_meta():
    return {key: {"label": cfg["label"]} for key, cfg in SERIES_STYLE.items()}


def render_ppi(fig, payload: dict):
    ax = _clear_figure(fig, polar=True)

    meas = payload["meas_sph"]
    prior = payload["prior_sph"]
    est = payload["est_sph"]
    gt = payload.get("gt_sph")

    scatter_map = {
        "meas": _scatter(ax, meas[:, 1], meas[:, 0], **SERIES_STYLE["meas"]),
        "gt": None,
        "est": _scatter(ax, est[:, 1], est[:, 0], **SERIES_STYLE["est"]),
        "prior": _scatter(ax, prior[:, 1], prior[:, 0], **SERIES_STYLE["prior"]),
    }
    if gt is not None:
        scatter_map["gt"] = _scatter(ax, gt[:, 1], gt[:, 0], **SERIES_STYLE["gt"])

    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_title("PPI (Range vs Azimuth)")
    ax.tick_params(colors="#334155")
    ax.title.set_color("#0f172a")
    ax.grid(True, color="#cbd5e1", alpha=0.25, linewidth=0.8)
    _style_legend(ax)
    fig.tight_layout()
    return {
        "ax": ax,
        "is_polar": True,
        "hover_mode": "ppi",
        "scatter_map": scatter_map,
        "labels": _series_meta(),
        "time": payload["time"],
        "range_map": {
            "meas": meas[:, 0],
            "gt": None if gt is None else gt[:, 0],
            "est": est[:, 0],
            "prior": prior[:, 0],
        },
        "azimuth_map": {
            "meas": meas[:, 1],
            "gt": None if gt is None else gt[:, 1],
            "est": est[:, 1],
            "prior": prior[:, 1],
        },
    }


def render_range_time(fig, payload: dict):
    ax = _clear_figure(fig)
    t = payload["time"]
    meas = payload["meas_sph"]
    prior = payload["prior_sph"]
    est = payload["est_sph"]
    gt = payload.get("gt_sph")

    scatter_map = {
        "meas": _scatter(ax, t, meas[:, 0], color=SERIES_STYLE["meas"]["color"], size=12, alpha=0.5, label=SERIES_STYLE["meas"]["label"]),
        "gt": None,
        "est": _scatter(ax, t, est[:, 0], **SERIES_STYLE["est"]),
        "prior": _scatter(ax, t, prior[:, 0], **SERIES_STYLE["prior"]),
    }
    if gt is not None:
        scatter_map["gt"] = _scatter(ax, t, gt[:, 0], **SERIES_STYLE["gt"])

    ax.set_title("Range vs Time")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Range")
    _style_axes(ax)
    _style_legend(ax)
    fig.tight_layout()
    return {
        "ax": ax,
        "is_polar": False,
        "hover_mode": "xy",
        "scatter_map": scatter_map,
        "labels": _series_meta(),
        "x_label": "Time (s)",
        "y_label": "Range",
        "x_map": {key: t for key in scatter_map},
        "y_map": {
            "meas": meas[:, 0],
            "gt": None if gt is None else gt[:, 0],
            "est": est[:, 0],
            "prior": prior[:, 0],
        },
    }


def render_azm_elv(fig, payload: dict):
    ax = _clear_figure(fig)
    meas = payload["meas_sph"]
    prior = payload["prior_sph"]
    est = payload["est_sph"]
    gt = payload.get("gt_sph")

    scatter_map = {
        "meas": _scatter(ax, meas[:, 1], meas[:, 2], **SERIES_STYLE["meas"]),
        "gt": None,
        "est": _scatter(ax, est[:, 1], est[:, 2], **SERIES_STYLE["est"]),
        "prior": _scatter(ax, prior[:, 1], prior[:, 2], **SERIES_STYLE["prior"]),
    }
    if gt is not None:
        scatter_map["gt"] = _scatter(ax, gt[:, 1], gt[:, 2], **SERIES_STYLE["gt"])

    ax.set_title("Azimuth vs Elevation")
    ax.set_xlabel("Azimuth (rad)")
    ax.set_ylabel("Elevation (rad)")
    _style_axes(ax)
    _style_legend(ax)
    fig.tight_layout()
    return {
        "ax": ax,
        "is_polar": False,
        "hover_mode": "xy",
        "scatter_map": scatter_map,
        "labels": _series_meta(),
        "x_label": "Azimuth (rad)",
        "y_label": "Elevation (rad)",
        "x_map": {
            "meas": meas[:, 1],
            "gt": None if gt is None else gt[:, 1],
            "est": est[:, 1],
            "prior": prior[:, 1],
        },
        "y_map": {
            "meas": meas[:, 2],
            "gt": None if gt is None else gt[:, 2],
            "est": est[:, 2],
            "prior": prior[:, 2],
        },
    }


def render_azm_time(fig, payload: dict):
    ax = _clear_figure(fig)
    t = payload["time"]
    meas = payload["meas_sph"]
    prior = payload["prior_sph"]
    est = payload["est_sph"]
    gt = payload.get("gt_sph")

    scatter_map = {
        "meas": _scatter(ax, t, meas[:, 1], **SERIES_STYLE["meas"]),
        "gt": None,
        "est": _scatter(ax, t, est[:, 1], **SERIES_STYLE["est"]),
        "prior": _scatter(ax, t, prior[:, 1], **SERIES_STYLE["prior"]),
    }
    if gt is not None:
        scatter_map["gt"] = _scatter(ax, t, gt[:, 1], **SERIES_STYLE["gt"])

    ax.set_title("Azimuth vs Time")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Azimuth (rad)")
    _style_axes(ax)
    _style_legend(ax)
    fig.tight_layout()
    return {
        "ax": ax,
        "is_polar": False,
        "hover_mode": "xy",
        "scatter_map": scatter_map,
        "labels": _series_meta(),
        "x_label": "Time (s)",
        "y_label": "Azimuth (rad)",
        "x_map": {key: t for key in scatter_map},
        "y_map": {
            "meas": meas[:, 1],
            "gt": None if gt is None else gt[:, 1],
            "est": est[:, 1],
            "prior": prior[:, 1],
        },
    }


def render_elv_time(fig, payload: dict):
    ax = _clear_figure(fig)
    t = payload["time"]
    meas = payload["meas_sph"]
    prior = payload["prior_sph"]
    est = payload["est_sph"]
    gt = payload.get("gt_sph")

    scatter_map = {
        "meas": _scatter(ax, t, meas[:, 2], **SERIES_STYLE["meas"]),
        "gt": None,
        "est": _scatter(ax, t, est[:, 2], **SERIES_STYLE["est"]),
        "prior": _scatter(ax, t, prior[:, 2], **SERIES_STYLE["prior"]),
    }
    if gt is not None:
        scatter_map["gt"] = _scatter(ax, t, gt[:, 2], **SERIES_STYLE["gt"])

    ax.set_title("Elevation vs Time")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Elevation (rad)")
    _style_axes(ax)
    _style_legend(ax)
    fig.tight_layout()
    return {
        "ax": ax,
        "is_polar": False,
        "hover_mode": "xy",
        "scatter_map": scatter_map,
        "labels": _series_meta(),
        "x_label": "Time (s)",
        "y_label": "Elevation (rad)",
        "x_map": {key: t for key in scatter_map},
        "y_map": {
            "meas": meas[:, 2],
            "gt": None if gt is None else gt[:, 2],
            "est": est[:, 2],
            "prior": prior[:, 2],
        },
    }
