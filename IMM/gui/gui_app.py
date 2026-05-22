import numpy as np
from tkinter import messagebox

import sys, os

if getattr(sys, 'frozen', False):
    BASE_DIR = sys._MEIPASS
else:
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

sys.path.append(BASE_DIR)

import customtkinter as ctk
import tkinter as tk
import pandas as pd
from tkinter import filedialog
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk
import matplotlib.pyplot as plt
from tkinter import ttk

from pipeline.pipeline_main import run_pipeline
from pipeline.conversion import cartesian_to_spherical
from gui.plot_panel import (
    plot_az_el,
    plot_az_time,
    plot_el_time,
    plot_ppi,
    plot_range_time,
    plot_innovation_time,
)

ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")


class App(ctk.CTk):

    def __init__(self):
        
        super().__init__()

        self.current_theme = "light"
        self.i = 0

        self.title("Trajectory Tracker")
        self.geometry("1300x750")

        self.meas_path = None
        self.gt_path = None
        self.ui_state = {}
        self.applied_state = None
        self.applied_error_state = None
        self.model_state = None
        self.q_entries = []
        self.weight_entries = []
        self.plot_cursors = []
        self.hover_connections = {}
        self.hover_annotations = {}

        # Layout
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.create_sidebar()
        self.create_main_area()
        self.create_right_panel()
        self.create_parameter_cards()
        self.regenerate_matrix_and_models()
        self.apply_changes()
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

    def create_sidebar(self):

        self.sidebar = ctk.CTkFrame(self, width=240)
        self.sidebar.grid(row=0, column=0, sticky="ns", padx=5, pady=5)

        # ---------------- SCROLLABLE ----------------
        self.sidebar_scroll = ctk.CTkFrame(self.sidebar, width=220)
        self.sidebar_scroll.pack(fill="both", expand=True)

        # ---------------- TITLE ----------------
        ctk.CTkLabel(
            self.sidebar_scroll,
            text="Controls",
            font=("Arial", 18, "bold")
        ).pack(pady=15)

        # ============================================================
        # DATA
        # ============================================================
        ctk.CTkLabel(self.sidebar_scroll, text="Data").pack(pady=(5, 0))

        meas_actions = ctk.CTkFrame(self.sidebar_scroll, fg_color="transparent")
        meas_actions.pack(fill="x", padx=10, pady=(5, 2))
        self.meas_btn = ctk.CTkButton(
            meas_actions,
            text="Load Measurements",
            command=self.browse_meas
        )
        self.meas_btn.pack(side="left", padx=(0, 6))
        self.clear_meas_btn = ctk.CTkButton(
            meas_actions,
            text="Clear",
            width=64,
            command=self.clear_meas
        )
        self.clear_meas_btn.pack(side="left")

        self.meas_label = ctk.CTkLabel(self.sidebar_scroll, text="No file", wraplength=180)
        self.meas_label.pack(pady=3)

        gt_actions = ctk.CTkFrame(self.sidebar_scroll, fg_color="transparent")
        gt_actions.pack(fill="x", padx=10, pady=(5, 2))
        self.gt_btn = ctk.CTkButton(
            gt_actions,
            text="Load Ground Truth",
            command=self.browse_gt
        )
        self.gt_btn.pack(side="left", padx=(0, 6))
        self.clear_gt_btn = ctk.CTkButton(
            gt_actions,
            text="Clear",
            width=64,
            command=self.clear_gt
        )
        self.clear_gt_btn.pack(side="left")

        self.gt_label = ctk.CTkLabel(self.sidebar_scroll, text="No file", wraplength=180)
        self.gt_label.pack(pady=3)

        # ============================================================
        # RUN BUTTON
        # ============================================================
        self.run_btn = ctk.CTkButton(
            self.sidebar_scroll,
            text="Run IMM",
            fg_color="#2563eb",
            hover_color="#1e40af",
            command=self.run_pipeline_ui
        )
        self.run_btn.pack(pady=15, padx=10)
        self.run_btn.configure(state="disabled")

        # ============================================================
        # MEASUREMENT ERROR
        # ============================================================
        self.r_err = self.add_sidebar_input("Range Error", 15)
        self.az_err = self.add_sidebar_input("Azimuth Noise (deg)", 0.2)
        self.el_err = self.add_sidebar_input("Elevation Noise (deg)", 0.1)
        for entry in (self.r_err, self.az_err, self.el_err):
            entry.bind("<KeyRelease>", lambda _e: self._mark_pending_changes())
            entry.bind("<FocusOut>", lambda _e: self._mark_pending_changes())

        self.apply_btn = ctk.CTkButton(
            self.sidebar_scroll,
            text="Apply Changes",
            fg_color="#0f766e",
            hover_color="#115e59",
            command=self.apply_changes
        )
        self.apply_btn.pack(pady=(8, 6), padx=10)

        self.apply_status = ctk.CTkLabel(
            self.sidebar_scroll,
            text="Pending changes. Click Apply Changes.",
            wraplength=200
        )
        self.apply_status.pack(pady=(0, 8))

        self._create_rmse_card(self.sidebar_scroll)

    def add_sidebar_input(self, text, default, parent=None):

        if parent is None:
            parent = self.sidebar_scroll

        frame = ctk.CTkFrame(parent)
        frame.pack(pady=3, padx=10, fill="x")

        label = ctk.CTkLabel(frame, text=text)
        label.pack(side="left")

        entry = ctk.CTkEntry(frame, width=80)
        entry.insert(0, str(default))
        entry.pack(side="right")

        return entry
    
    def on_closing(self):
        # print("Closing application...")

        try:
            # Stop mplcursors safely
            self._clear_plot_cursors()

            # Cancel all pending after callbacks
            for after_id in self.tk.call('after', 'info'):
                try:
                    self.after_cancel(after_id)
                except:
                    pass

        except Exception as e:
            print("Cleanup error:", e)

        try:
            self.quit()
        except:
            pass

        try:
            self.destroy()
        except:
            pass

        import os
        os._exit(0)

    # ---------------- CENTER ----------------
    def create_main_area(self):

        self.main = ctk.CTkFrame(self)
        self.main.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)

        # =========================
        # TOP ROW (title + dropdown)
        # =========================
        self.top_row = ctk.CTkFrame(self.main)
        self.top_row.grid(row=0, column=0, sticky="ew")

        self.top_row.configure(fg_color="transparent")
        self.top_row.grid_columnconfigure(1, weight=1)

        # LEFT: Title (acts like tab)
        self.title_label = ctk.CTkLabel(
            self.top_row,
            text="PPI",
            font=("Segoe UI", 12, "bold")
        )
        self.title_label.grid(row=0, column=0, padx=5, pady=2, sticky="w")

        # RIGHT: Dropdown
        self.plot_selector = ctk.CTkOptionMenu(
            self.top_row,
            values=[
                "PPI",
                "Range-Time",
                "Azimuth-Time",
                "Elevation-Time",
                "Azimuth-Elevation"
            ],
            command=self.on_plot_selected
        )

        self.plot_selector.configure(
            width=140,
            height=28,
            fg_color="#2563eb",
            button_color="#1e40af",
            button_hover_color="#1e3a8a",
            text_color="white"
        )

        self.plot_selector.grid(row=0, column=1, padx=10, pady=2, sticky="e")
        self.plot_selector.set("PPI")

        # =========================
        # PLOT AREA (FULL WIDTH)
        # =========================
        self.plot_frame = ctk.CTkFrame(self.main)
        self.plot_frame.grid(row=1, column=0, sticky="nsew")

        self.main.grid_rowconfigure(1, weight=1)
        self.main.grid_columnconfigure(0, weight=1)

        # =========================
        # PLOT INIT
        # =========================
        self.fig_ppi = plt.figure(figsize=(5, 5))
        self.ax_ppi = self.fig_ppi.add_subplot(111, projection="polar")
        # Ensure PPI uses radar convention immediately on creation
        try:
            self.ax_ppi.set_theta_zero_location("N")
            self.ax_ppi.set_theta_direction(-1)
        except Exception:
            pass

        self.canvas_ppi, self.toolbar_ppi = self._create_canvas_with_toolbar(
            self.fig_ppi, self.plot_frame  
        )

        self._enable_scroll_zoom(self.fig_ppi, self.ax_ppi, is_polar=True)

        # reuse same axis
        self.ax_plot = self.ax_ppi
        self.canvas_plot = self.canvas_ppi

    def on_plot_selected(self, choice):
        if not hasattr(self, "last_result"):
            return

        result = self.last_result

        self._clear_all_plots(choice)

        # =========================
        # Safe time axis
        # =========================
        base_len = len(result.get("r_m", []))
        t = np.arange(base_len)

        t_pred = np.arange(len(result.get("r_p", [])))

        # =========================
        # PPI
        # =========================
        if choice == "PPI":
            sc = plot_ppi(
                self.ax_plot,
                result.get("r_gt"), result.get("az_gt"),
                result["r_m"], result["az_m"],
                result["r_f"], result["az_f"],
                r_p=result.get("r_p"),
                az_p=result.get("az_p")
            )

            valid_sc = {k: v for k, v in sc.items() if v is not None}

            self._attach_ppi_hover(
                valid_sc,
                t,
                {
                    "gt": result.get("r_gt"),
                    "meas": result["r_m"],
                    "est": result["r_f"],
                    "pred": result.get("r_p", [])
                },
                {
                    "gt": result.get("az_gt"),
                    "meas": result["az_m"],
                    "est": result["az_f"],
                    "pred": result.get("az_p", [])
                },
                {
                    "gt": "Ground Truth",
                    "meas": "Measurements",
                    "est": "Estimates",
                    "pred": "Prediction"
                }
            )

        # =========================
        # RANGE-TIME
        # =========================
        elif choice == "Range-Time":
            sc = plot_range_time(
                self.ax_plot,
                t,
                result.get("r_gt"),
                result["r_m"],
                result["r_f"],
                r_p=result.get("r_p")
            )
            valid_sc = {k: v for k, v in sc.items() if v is not None}
            self._attach_time_value_hover(
                valid_sc,
                {"gt": t, "meas": t, "est": t, "pred": t_pred},
                {
                    "gt": result.get("r_gt") if "r_gt" in result else [],
                    "meas": result.get("r_m", []),
                    "est": result.get("r_f", []),
                    "pred": result.get("r_p", [])
                },
                {"gt": "Ground Truth", "meas": "Measurements", "est": "Estimates", "pred": "Prediction"}
            )

        # =========================
        # AZIMUTH-TIME
        # =========================
        elif choice == "Azimuth-Time":
            sc = plot_az_time(
                self.ax_plot,
                t,
                result.get("az_gt"),
                result["az_m"],
                result["az_f"],
                az_p=result.get("az_p")
            )
            valid_sc = {k: v for k, v in sc.items() if v is not None}
            self._attach_time_value_hover(
                valid_sc,
                {"gt": t, "meas": t, "est": t, "pred": t_pred},
                {
                    "gt": result.get("az_gt") if "az_gt" in result else [],
                    "meas": result.get("az_m", []),
                    "est": result.get("az_f", []),
                    "pred": result.get("az_p", [])
                },
                {"gt": "Ground Truth", "meas": "Measurements", "est": "Estimates", "pred": "Prediction"}
            )

        # =========================
        # ELEVATION-TIME
        # =========================
        elif choice == "Elevation-Time":

            el_gt = np.array(result.get("elv_gt", []), dtype=float, copy=True)
            el_m  = np.array(result.get("elv_m", []), dtype=float, copy=True)
            el_f  = np.array(result.get("elv_f", []), dtype=float, copy=True)
            el_p  = np.array(result.get("elv_p", []), dtype=float, copy=True)
            
            if len(el_p) == 0:
                el_p = el_f.copy()

            # -----------------------------
            # ALIGN LENGTHS (CRITICAL)
            # -----------------------------
            n = min(len(t), len(el_f))
            t_el = t[:n]
            el_f = el_f[:n]

            if len(el_gt) > 0:
                el_gt = el_gt[:n]
            if len(el_m) > 0:
                el_m = el_m[:n]
            if len(el_p) > 0:
                el_p = el_p[:n]

            # -----------------------------
            # CLEAN NaNs
            # -----------------------------
            el_f = np.nan_to_num(el_f, nan=0.0)
            el_p = np.nan_to_num(el_p, nan=0.0)

            # -----------------------------
            # PLOT
            # -----------------------------
            sc = plot_el_time(
                self.ax_plot,
                t_el,
                el_gt,
                el_m,
                el_f,
                el_p=el_p
            )

            # -----------------------------
            # FORCE ESTIMATE VISIBILITY (KEY)
            # -----------------------------
            if sc.get("est") is not None:
                sc["est"].set_zorder(5)
                sc["est"].set_sizes([10])        # bigger

            if sc.get("gt") is not None:
                sc["gt"].set_alpha(0.6)          # fade GT slightly

            valid_sc = {k: v for k, v in sc.items() if v is not None}

            # -----------------------------
            # HOVER (FIXED TIME)
            # -----------------------------
            t_pred = t_el if el_p is not None else np.array([])

            self._attach_time_value_hover(
                valid_sc,
                {"gt": t_el, "meas": t_el, "est": t_el, "pred": t_pred},
                {
                    "gt": el_gt,
                    "meas": el_m,
                    "est": el_f,
                    "pred": el_p if el_p is not None else []
                },
                {"gt": "Ground Truth", "meas": "Measurements", "est": "Estimates", "pred": "Prediction"}
            )

        # =========================
        # AZIMUTH-ELEVATION
        # =========================
        elif choice == "Azimuth-Elevation":
            sc = plot_az_el(
                self.ax_plot,
                result.get("az_gt"), result.get("elv_gt"),
                result["az_m"], result["elv_m"],
                result["az_f"], result["elv_f"],
                az_p=result.get("az_p"),
                el_p=result.get("elv_p")
            )

            valid_sc = {k: v for k, v in sc.items() if v is not None}

            self._attach_time_value_hover(
                valid_sc,
                {
                    "gt": result.get("az_gt", []),
                    "meas": result.get("az_m", []),
                    "est": result.get("az_f", []),
                    "pred": result.get("az_p", [])
                },
                {
                    "gt": result.get("elv_gt", []),
                    "meas": result.get("elv_m", []),
                    "est": result.get("elv_f", []),
                    "pred": result.get("elv_p", [])
                },
                {
                    "gt": "Ground Truth (Az-El)",
                    "meas": "Measurements (Az-El)",
                    "est": "Estimates (Az-El)",
                    "pred": "Prediction (Az-El)"
                }
            )

        elif choice == "Innovation-Time":
            innovation = result.get("innovation_r", [])

            plot_innovation_time(self.ax_plot, t, innovation)

            self.canvas_plot.draw_idle()
            return  # important (avoid double hover)

        self.canvas_plot.draw_idle()


    def on_tab_change(self, event):
        tab_text = event.widget.tab(event.widget.index("current"))["text"]

        if tab_text == "Plots":
            # show dropdown
            self.plot_controls_frame.pack(fill="x", pady=20)

            # hide graph area
            self.plot_display_frame.pack_forget()

        else:
            self.plot_controls_frame.pack_forget()
            self.plot_display_frame.pack_forget()

    def _create_canvas_with_toolbar(self, fig, parent):
        frame = ctk.CTkFrame(parent)
        frame.pack(fill="both", expand=True)
        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        toolbar = NavigationToolbar2Tk(canvas, frame)
        toolbar.update()
        return canvas, toolbar

    def _enable_scroll_zoom(self, fig, ax, is_polar=False):
        def on_scroll(event):
            if event.inaxes != ax:
                return
            base_scale = 1.15
            scale = (1 / base_scale) if event.button == "up" else base_scale

            if is_polar:
                rmin, rmax = ax.get_ylim()
                r_center = event.ydata if event.ydata is not None else (rmin + rmax) / 2
                new_rmin = r_center - (r_center - rmin) * scale
                new_rmax = r_center + (rmax - r_center) * scale
                new_rmin = max(0.0, new_rmin)
                if new_rmax > new_rmin:
                    ax.set_ylim(new_rmin, new_rmax)
            else:
                x_min, x_max = ax.get_xlim()
                y_min, y_max = ax.get_ylim()
                x_center = event.xdata if event.xdata is not None else (x_min + x_max) / 2
                y_center = event.ydata if event.ydata is not None else (y_min + y_max) / 2

                new_xmin = x_center - (x_center - x_min) * scale
                new_xmax = x_center + (x_max - x_center) * scale
                new_ymin = y_center - (y_center - y_min) * scale
                new_ymax = y_center + (y_max - y_center) * scale

                if new_xmax > new_xmin and new_ymax > new_ymin:
                    ax.set_xlim(new_xmin, new_xmax)
                    ax.set_ylim(new_ymin, new_ymax)

            fig.canvas.draw_idle()

        fig.canvas.mpl_connect("scroll_event", on_scroll)

    def create_right_panel(self):

        self.right = ctk.CTkFrame(self, width=260)
        self.right.grid(row=0, column=2, sticky="ns", padx=10, pady=5)

        # ---------------- SCROLLABLE ----------------
        self.right_scroll = ctk.CTkScrollableFrame(self.right, width=240)
        self.right_scroll.pack(fill="both", expand=True)

        # ============================================================
        # MODEL CONFIGURATION
        # ============================================================
        ctk.CTkLabel(
            self.right_scroll,
            text="Model Configuration",
            font=("Arial", 16, "bold")
        ).pack(pady=(10, 5))

        self.cv_entry = self.add_input("CV Models", 1)
        self.ca_entry = self.add_input("CA Models", 1)
        self.ct_entry = self.add_input("CT Models", 1)
        self._bind_model_count_events()

        self.update_models_btn = ctk.CTkButton(
        self.right_scroll,
        text="Update Models",
        height=30,
        command=self.regenerate_matrix_and_models
        )
        self.update_models_btn.pack(pady=(5, 10))

        self.cards_area = ctk.CTkFrame(self.right_scroll, fg_color="transparent")
        self.cards_area.pack(fill="both", expand=True, padx=4, pady=4)

    def create_parameter_cards(self):
        # Fixed stacked layout in right sidebar.
        self.q_card, self.q_body, q_header = self._create_collapsible_card(
            self.cards_area, "Q Multipliers", width=230, height=165
        )
        self.q_card.pack(fill="x", padx=2, pady=(2, 4))
        self.q_container = ctk.CTkScrollableFrame(self.q_body, fg_color="transparent", height=118)
        self.q_container.pack(fill="both", expand=True, padx=2, pady=(0, 2))

        self.weights_card, self.weights_body, weights_header = self._create_collapsible_card(
            self.cards_area, "Initial Filter Weights", width=230, height=180
        )
        self.weights_card.pack(fill="x", padx=2, pady=4)
        self.weights_header_actions = ctk.CTkFrame(self.weights_body, fg_color="transparent")
        self.weights_header_actions.pack(fill="x", padx=4, pady=(2, 2))
        self.normalize_btn = ctk.CTkButton(
            self.weights_header_actions,
            text="Normalize Weights",
            width=98,
            height=24,
            command=self.normalize_weight_inputs
        )
        self.normalize_btn.pack(anchor="e")
        self.weights_container = ctk.CTkScrollableFrame(self.weights_body, fg_color="transparent", height=108)
        self.weights_container.pack(pady=1, padx=4, fill="both", expand=True)

        self.pi_card, self.pi_body, pi_header = self._create_collapsible_card(
            self.cards_area, "Transition Matrix (PI)", width=230, height=260
        )
        self.pi_card.pack(fill="x", padx=2, pady=4)
        self.pi_controls = ctk.CTkFrame(self.pi_body, fg_color="transparent")
        self.pi_controls.pack(fill="x", padx=4, pady=(1, 2))

        self.pi_expand_btn = ctk.CTkButton(
            self.pi_controls,
            text="Expand",
            width=76,
            height=24,
            command=self.toggle_pi_size
        )
        self.pi_expand_btn.pack(side="right")
        self.pi_canvas_container = ctk.CTkFrame(self.pi_body, fg_color="#ffffff", corner_radius=8)
        self.pi_canvas_container.pack(fill="both", expand=True, padx=4, pady=(0, 4))
        self.pi_canvas = tk.Canvas(self.pi_canvas_container, height=160, width=210, highlightthickness=0)
        self.pi_vscroll = ttk.Scrollbar(self.pi_canvas_container, orient="vertical", command=self.pi_canvas.yview)
        self.pi_hscroll = ttk.Scrollbar(self.pi_canvas_container, orient="horizontal", command=self.pi_canvas.xview)
        self.pi_canvas.configure(yscrollcommand=self.pi_vscroll.set, xscrollcommand=self.pi_hscroll.set)
        self.pi_canvas.grid(row=0, column=0, sticky="nsew")
        self.pi_vscroll.grid(row=0, column=1, sticky="ns")
        self.pi_hscroll.grid(row=1, column=0, sticky="ew")
        self.pi_canvas_container.grid_columnconfigure(0, weight=1)
        self.pi_canvas_container.grid_rowconfigure(0, weight=1)
        self.pi_container = ctk.CTkFrame(self.pi_canvas, fg_color="transparent")
        self.pi_window = self.pi_canvas.create_window((0, 0), window=self.pi_container, anchor="nw")
        self.pi_container.bind(
            "<Configure>",
            lambda _e: self.pi_canvas.configure(scrollregion=self.pi_canvas.bbox("all"))
        )
        self.pi_size_expanded = False
        self.pi_entries = []

    def _create_rmse_card(self, parent):
        self.rmse_card, self.rmse_body, _rmse_header = self._create_collapsible_card(
            parent, "RMSE", width=236, height=1
        )
        # Let this card grow naturally with content up to a capped body height.
        self.rmse_card.pack_propagate(True)
        self.rmse_card.pack(fill="x", padx=10, pady=(2, 8))
        self.rmse_max_body_height = 156
        self.rmse_values_frame = ctk.CTkFrame(
            self.rmse_body,
            fg_color="transparent",
            height=100
        )
        self.rmse_values_frame.pack(fill="both", expand=True, padx=2, pady=(0, 2))
        self.rmse_label = self._create_rmse_row(
            self.rmse_values_frame,
            "3D Position RMSE:",
            "--",
            value_suffix="",
            bold=True,
            top_pad=3,
        )
        self.rmse_range = self._create_rmse_row(self.rmse_values_frame, "Range RMSE:", "--")
        self.rmse_az = self._create_rmse_row(self.rmse_values_frame, "Azimuth RMSE:", "--", value_suffix="°")
        self.rmse_el = self._create_rmse_row(
            self.rmse_values_frame,
            "Elevation RMSE:",
            "--",
            value_suffix="°",
            bottom_pad=2,
        )
        self._update_rmse_card_layout()

    def _create_rmse_row(self, parent, name, initial_value, value_suffix="", bold=False, top_pad=0, bottom_pad=1):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=6, pady=(top_pad, bottom_pad))
        row.grid_columnconfigure(0, weight=1)
        row.grid_columnconfigure(1, weight=0)
        ctk.CTkLabel(row, text=name, anchor="w").grid(row=0, column=0, sticky="w")
        value_font = ("Arial", 14, "bold") if bold else ("Arial", 12)
        value_label = ctk.CTkLabel(row, text=f"{initial_value}{value_suffix}", anchor="e", font=value_font)
        value_label.grid(row=0, column=1, sticky="e", padx=(8, 0))
        value_label._suffix = value_suffix  # type: ignore[attr-defined]
        return value_label

    def _create_collapsible_card(self, parent, title, width=220, height=220):
        card = ctk.CTkFrame(parent, width=width, height=height, corner_radius=10, fg_color="#eef3fb", border_width=1, border_color="#d7e3f6")
        card.pack_propagate(False)
        header = ctk.CTkFrame(card, fg_color="transparent")
        header.pack(fill="x", padx=6, pady=(4, 2))
        title_label = ctk.CTkLabel(header, text=title, font=("Arial", 12, "bold"), text_color="#1f3c88")
        title_label.pack(side="left")
        body = ctk.CTkFrame(card, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=2, pady=(0, 2))
        return card, body, header

    def _make_draggable(self, parent, widget, drag_handle, x=0, y=0):
        widget.place(x=x, y=y)
        widget._drag_origin = (x, y)  # type: ignore[attr-defined]
        widget._default_origin = (x, y)  # type: ignore[attr-defined]
        widget._drag_offset = (0, 0)  # type: ignore[attr-defined]
        widget._drag_enabled = False  # type: ignore[attr-defined]

        def start_drag(event):
            if not widget._drag_enabled:  # type: ignore[attr-defined]
                return
            drag_handle.configure(cursor="fleur")
            widget._drag_offset = (event.x, event.y)  # type: ignore[attr-defined]

        def do_drag(event):
            if not widget._drag_enabled:  # type: ignore[attr-defined]
                return
            ox, oy = widget._drag_offset  # type: ignore[attr-defined]
            nx = widget.winfo_x() + (event.x - ox)
            ny = widget.winfo_y() + (event.y - oy)
            widget.place(x=nx, y=ny)

        def end_drag(_event):
            if not widget._drag_enabled:  # type: ignore[attr-defined]
                return
            drag_handle.configure(cursor="hand2")
            px, py = widget.winfo_x(), widget.winfo_y()
            pw, ph = widget.winfo_width(), widget.winfo_height()
            mw, mh = parent.winfo_width(), parent.winfo_height()
            if px < 0 or py < 0 or (px + pw) > mw or (py + ph) > mh:
                ox, oy = widget._drag_origin  # type: ignore[attr-defined]
                widget.place(x=ox, y=oy)
            else:
                widget._drag_origin = (px, py)  # type: ignore[attr-defined]

        drag_handle.configure(cursor="hand2")
        drag_handle.bind("<Button-1>", start_drag)
        drag_handle.bind("<B1-Motion>", do_drag)
        drag_handle.bind("<ButtonRelease-1>", end_drag)
        move_btn = getattr(widget, "_move_btn", None)
        if move_btn is None:
            return
        def toggle_move():
            enabled = not widget._drag_enabled  # type: ignore[attr-defined]
            widget._drag_enabled = enabled  # type: ignore[attr-defined]
            if enabled:
                move_btn.configure(text="Lock")
                drag_handle.configure(cursor="hand2")
            else:
                move_btn.configure(text="Move")
                ox, oy = widget._default_origin  # type: ignore[attr-defined]
                widget.place(x=ox, y=oy)
                widget._drag_origin = (ox, oy)  # type: ignore[attr-defined]
                drag_handle.configure(cursor="arrow")
        move_btn.configure(command=toggle_move)

    def normalize_weight_inputs(self):
        values = np.array(self._read_dynamic_values(self.weight_entries, fallback=0.0), dtype=float)
        total = float(np.sum(values))
        if total <= 0:
            return
        normalized = values / total
        for entry, value in zip(self.weight_entries, normalized):
            entry.delete(0, "end")
            entry.insert(0, f"{value:.4f}")
        self._mark_model_pending()

    def build_PI_matrix(self):
        existing = self._read_pi_values()

        # clear old matrix
        for widget in self.pi_container.winfo_children():
            widget.destroy()

        self.pi_entries = []

        # total models
        n = self._safe_int(self.cv_entry.get()) + self._safe_int(self.ca_entry.get()) + self._safe_int(self.ct_entry.get())

        if n <= 0:
            return

        compact_h = min(300, max(180, 100 + n * 20))
        if getattr(self, "pi_size_expanded", False):
            self.pi_card.configure(width=300, height=max(360, compact_h + 80))
            self.pi_canvas.configure(width=270, height=max(230, compact_h))
        else:
            self.pi_card.configure(width=230, height=compact_h)
            self.pi_canvas.configure(width=210, height=max(100, compact_h - 90))

        default_pi = None
        if n == 3:
            default_pi = np.array([
                [0.90, 0.05, 0.05],
                [0.05, 0.90, 0.05],
                [0.05, 0.05, 0.90],
            ], dtype=float)
        else:
            stay = 0.95
            switch = (1 - stay) / (n - 1) if n > 1 else 0

        for i in range(n):
            row_frame = ctk.CTkFrame(self.pi_container)
            row_frame.pack(pady=2)

            row_entries = []
            for j in range(n):
                entry = ctk.CTkEntry(row_frame, width=60)

                if existing is not None and i < existing.shape[0] and j < existing.shape[1]:
                    entry.insert(0, str(existing[i, j]))
                elif default_pi is not None:
                    entry.insert(0, str(default_pi[i, j]))
                elif i == j:
                    entry.insert(0, str(stay))
                else:
                    entry.insert(0, str(round(switch, 3)))

                entry.pack(side="left", padx=3)
                row_entries.append(entry)
                entry.bind("<KeyRelease>", lambda _e: self._mark_model_pending())
                entry.bind("<FocusOut>", lambda _e: self._mark_model_pending())

            self.pi_entries.append(row_entries)

    def _bind_model_count_events(self):
        for entry in (self.cv_entry, self.ca_entry, self.ct_entry):
            entry.bind("<FocusOut>", lambda _e: self.on_model_count_changed())
            entry.bind("<Return>", lambda _e: self.on_model_count_changed())

    def _safe_int(self, value, default=0):
        try:
            return int(value)
        except Exception:
            return default

    def on_model_count_changed(self):
        self._mark_model_pending("Model count changed. Click Regenerate Matrix.")

    def _total_models_from_inputs(self):
        cv = self._safe_int(self.cv_entry.get())
        ca = self._safe_int(self.ca_entry.get())
        ct = self._safe_int(self.ct_entry.get())
        return cv + ca + ct

    def _read_dynamic_values(self, entries, fallback=1.0):
        values = []
        for entry in entries:
            try:
                values.append(float(entry.get()))
            except Exception:
                values.append(fallback)
        return values

    def refresh_dynamic_parameter_fields(self):
        cv = self._safe_int(self.cv_entry.get())
        ca = self._safe_int(self.ca_entry.get())
        ct = self._safe_int(self.ct_entry.get())
        n = cv + ca + ct
        if n <= 0:
            n = 1

        q_defaults = [0.01, 0.1, 0.05]
        old_q = self._read_dynamic_values(self.q_entries, fallback=1.0)
        default_weights = []
        if cv > 0:
            default_weights.extend([0.5 / cv] * cv)
        if ca > 0:
            default_weights.extend([0.3 / ca] * ca)
        if ct > 0:
            default_weights.extend([0.2 / ct] * ct)
        if len(default_weights) != n:
            default_weights = [1.0 / max(1, n)] * n
        old_w = self._read_dynamic_values(self.weight_entries, fallback=0.0)

        for widget in self.q_container.winfo_children():
            widget.destroy()
        for widget in self.weights_container.winfo_children():
            widget.destroy()

        self.q_entries = []
        self.weight_entries = []

        q_names = []
        q_names.extend([f"CV{i + 1}" for i in range(max(0, cv))])
        q_names.extend([f"CA{i + 1}" for i in range(max(0, ca))])
        q_names.extend([f"CT{i + 1}" for i in range(max(0, ct))])
        if not q_names:
            q_names = ["Model 1"]

        for i in range(n):
            q_default = old_q[i] if i < len(old_q) else (q_defaults[i] if i < len(q_defaults) else 0.01)
            q_name = q_names[i] if i < len(q_names) else f"Model {i + 1}"
            row = ctk.CTkFrame(self.q_container)
            row.pack(fill="x", padx=2, pady=1)
            ctk.CTkLabel(row, text=q_name, width=54, anchor="w").pack(side="left", padx=(4, 2))
            q_entry = ctk.CTkEntry(row, width=76)
            q_entry.insert(0, str(q_default))
            q_entry.pack(side="right", padx=(2, 4), pady=1)
            self.q_entries.append(q_entry)
            q_entry.bind("<KeyRelease>", lambda _e: self._mark_model_pending())
            q_entry.bind("<FocusOut>", lambda _e: self._mark_model_pending())

        weight_grid = ctk.CTkFrame(self.weights_container, fg_color="transparent")
        weight_grid.pack(fill="x", expand=True, padx=2, pady=2)
        weight_cols = 2
        for i in range(n):
            if i < len(old_w) and np.isfinite(old_w[i]) and old_w[i] > 0:
                w_default = old_w[i]
            else:
                w_default = default_weights[i]
            item = ctk.CTkFrame(weight_grid)
            r, c = divmod(i, weight_cols)
            item.grid(row=r, column=c, padx=2, pady=2, sticky="ew")
            ctk.CTkLabel(item, text=f"M{i + 1}", width=24).pack(side="left", padx=(3, 1))
            w_entry = ctk.CTkEntry(item, width=52)
            w_entry.insert(0, f"{w_default:.4f}")
            w_entry.pack(side="right", padx=(2, 5), pady=3)
            self.weight_entries.append(w_entry)
            w_entry.bind("<KeyRelease>", lambda _e: self._mark_model_pending())
            w_entry.bind("<FocusOut>", lambda _e: self._mark_model_pending())

    def _read_pi_values(self):
        if len(self.pi_entries) == 0:
            return None
        try:
            return np.array([
                [float(e.get()) for e in row]
                for row in self.pi_entries
            ], dtype=float)
        except Exception:
            return None

    # ---------------- HELPERS ----------------

    def add_input(self, label, default):

        frame = ctk.CTkFrame(self.right_scroll)
        frame.pack(pady=3, padx=10, fill="x")

        ctk.CTkLabel(frame, text=label).pack(side="left")

        entry = ctk.CTkEntry(frame, width=80)
        entry.delete(0, "end")
        entry.insert(0, str(default))
        entry.pack(side="right")

        return entry


    def browse_meas(self):
        self.meas_path = filedialog.askopenfilename()
        if self.meas_path:
            self.meas_label.configure(text=os.path.basename(self.meas_path))
            self._set_status("Measurements loaded.")


    def browse_gt(self):
        self.gt_path = filedialog.askopenfilename()
        if self.gt_path:
            self.gt_label.configure(text=os.path.basename(self.gt_path))
            self._set_status("Ground truth loaded.")

    def clear_meas(self):
        self.meas_path = None
        self.meas_label.configure(text="No file")
        self._clear_visual_results()
        self._set_status("Measurements cleared.")

    def clear_gt(self):
        self.gt_path = None
        self.gt_label.configure(text="No file")
        self._clear_visual_results()
        self._set_status("Ground truth cleared.")


    def get_PI(self):
        return self._read_pi_values()


    def get_model_counts(self):
        try:
            return (
                int(self.cv_entry.get()),
                int(self.ca_entry.get()),
                int(self.ct_entry.get())
            )
        except Exception:
            return (0, 0, 0)

    def _parse_model_state(self):
        cv, ca, ct = self.get_model_counts()
        if cv < 0 or ca < 0 or ct < 0:
            raise ValueError("Model counts must be non-negative.")

        n = cv + ca + ct
        if n <= 0:
            raise ValueError("At least one model must be selected.")

        q_values = np.array(self._read_dynamic_values(self.q_entries, fallback=1.0), dtype=float)
        if q_values.size != n:
            raise ValueError("Q multipliers count must match total number of models.")
        if not np.isfinite(q_values).all():
            raise ValueError("Q multipliers must be finite numbers.")

        weights = np.array(self._read_dynamic_values(self.weight_entries, fallback=0.0), dtype=float)
        if weights.size != n:
            raise ValueError("Weights count must match total number of models.")
        if not np.isfinite(weights).all():
            raise ValueError("Weights must be finite numbers.")
        if np.any(weights < 0):
            raise ValueError("Weights must be non-negative.")
        w_sum = float(np.sum(weights))
        if w_sum <= 0:
            raise ValueError("Sum of weights must be positive.")
        weights = weights / w_sum

        pi = self.get_PI()
        if pi is not None:
            if pi.shape != (n, n):
                raise ValueError(f"PI matrix must be {n}x{n}.")
            if not np.isfinite(pi).all():
                raise ValueError("PI matrix must contain finite values.")
            row_sums = pi.sum(axis=1, keepdims=True)
            if np.any(row_sums <= 0):
                raise ValueError("Each PI row sum must be positive.")
            pi = pi / row_sums

        # Aggregate dynamic per-model Q values to backend's 3 controls.
        idx = 0
        q_cv = float(np.mean(q_values[idx:idx + cv])) if cv > 0 else 1.0
        idx += cv
        q_ca = float(np.mean(q_values[idx:idx + ca])) if ca > 0 else 1.0
        idx += ca
        q_ct = float(np.mean(q_values[idx:idx + ct])) if ct > 0 else 1.0

        return {
            "num_cv": cv,
            "num_ca": ca,
            "num_ct": ct,
            "q_values": q_values.tolist(),
            "q_cv": q_cv,
            "q_ca": q_ca,
            "q_ct": q_ct,
            "init_weights": weights.tolist(),
            "PI": pi,
        }

    def _parse_error_state(self):
        r_err = float(self.r_err.get())
        az_err = np.deg2rad(float(self.az_err.get()))
        el_err = np.deg2rad(float(self.el_err.get()))
        if r_err < 0:
            raise ValueError("Range error must be non-negative.")
        return {"meas_noise": (r_err, az_err, el_err)}

    def regenerate_matrix_and_models(self):
        self.refresh_dynamic_parameter_fields()
        self.build_PI_matrix()
        self.model_state = self._parse_model_state()
        self.ui_state["model"] = dict(self.model_state)
        if self.applied_error_state is not None:
            self.applied_state = {**self.model_state, **self.applied_error_state}
            self._set_status("Model widgets regenerated.")
            self.run_btn.configure(state="normal")
        else:
            self.applied_state = None
            self._set_status("Model widgets regenerated. Apply error changes.")
            self.run_btn.configure(state="disabled")

    def _mark_pending_changes(self):
        self.ui_state["errors"] = self._parse_error_state_safe()
        self.applied_error_state = None
        self.applied_state = None
        if hasattr(self, "run_btn"):
            self.run_btn.configure(state="disabled")
        self._set_status("Pending changes. Click Apply Changes.")

    def _mark_model_pending(self, status_text="Model parameters changed. Click Regenerate Matrix."):
        self.applied_state = None
        self.model_state = None
        if hasattr(self, "run_btn"):
            self.run_btn.configure(state="disabled")
        self._set_status(status_text)

    def _parse_error_state_safe(self):
        try:
            return self._parse_error_state()
        except Exception:
            return None

    def apply_changes(self):
        try:
            # Always parse latest model state so Q/weights/PI edits propagate
            # without requiring a separate regenerate step.
            self.model_state = self._parse_model_state()
            self.ui_state["model"] = dict(self.model_state)

            error_state = self._parse_error_state()
            self.ui_state["errors"] = dict(error_state)
            self.applied_error_state = dict(error_state)
            self.applied_state = {**self.model_state, **self.applied_error_state}
            self._set_status("Settings updated. Click Run IMM to apply.")
            self.run_btn.configure(state="normal")
        except Exception as exc:
            self._set_status(f"Apply failed: {exc}")
            self.run_btn.configure(state="disabled")

    def _set_status(self, message):
        if hasattr(self, "apply_status"):
            self.apply_status.configure(text=message)

    def _clear_visual_results(self):
        self._reset_rmse_labels()
        self._clear_all_plots()

    def _reset_rmse_labels(self):
        self.rmse_label.configure(text="--")
        self.rmse_range.configure(text="--")
        self.rmse_az.configure(text="--°")
        self.rmse_el.configure(text="--°")
        self._update_rmse_card_layout()

    def _update_rmse_card_layout(self):
        # Cap card body height and let vertical scroll appear only when needed.
        self.update_idletasks()
        req_h = self.rmse_values_frame.winfo_reqheight()
        body_h = min(self.rmse_max_body_height, max(84, req_h + 2))
        self.rmse_values_frame.configure(height=body_h)

    def _clear_all_plots(self, choice=None):
        if choice is None:
            choice = self.plot_selector.get() if hasattr(self, "plot_selector") else "PPI"
        # clear old hover cursors
        self._clear_plot_cursors()

        # reset entire figure
        self.fig_ppi.clf()

        # recreate correct axis
        if choice == "PPI":
            self.ax_plot = self.fig_ppi.add_subplot(111, projection="polar")
            # Ensure PPI uses radar convention immediately when recreated
            try:
                self.ax_plot.set_theta_zero_location("N")
                self.ax_plot.set_theta_direction(-1)
            except Exception:
                pass
            is_polar = True
        else:
            self.ax_plot = self.fig_ppi.add_subplot(111)
            is_polar = False

        self.ax_plot.grid(True)

        self._enable_scroll_zoom(self.fig_ppi, self.ax_plot, is_polar=is_polar)

    def _clear_plot_cursors(self):
        for canvas, cid in list(self.hover_connections.items()):
            try:
                canvas.mpl_disconnect(cid)
            except Exception:
                pass
        self.hover_connections = {}

        for annot in self.hover_annotations.values():
            try:
                annot.set_visible(False)
                annot.remove()
            except Exception:
                pass
        self.hover_annotations = {}

        self.plot_cursors = []

    def _attach_time_value_hover(self, scatter_map, x_map, y_map, labels):
        valid_scatter_map = {k: v for k, v in scatter_map.items() if v is not None}
        if not valid_scatter_map:
            return

        first_scatter = next(iter(valid_scatter_map.values()))
        ax = first_scatter.axes
        canvas = ax.figure.canvas

        if canvas in self.hover_connections:
            try:
                canvas.mpl_disconnect(self.hover_connections[canvas])
            except Exception:
                pass
            self.hover_connections.pop(canvas, None)

        if canvas in self.hover_annotations:
            try:
                self.hover_annotations[canvas].remove()
            except Exception:
                pass
            self.hover_annotations.pop(canvas, None)

        annot = ax.annotate(
            "",
            xy=(0, 0),
            xytext=(10, 10),
            textcoords="offset points",
            bbox=dict(boxstyle="round", fc="yellow"),
            arrowprops=dict(arrowstyle="->"),
        )
        annot.set_visible(False)
        self.hover_annotations[canvas] = annot

        def on_move(event):
            if event.inaxes != ax:
                if annot.get_visible():
                    annot.set_visible(False)
                    canvas.draw_idle()
                return

            show_annot = False
            for key, sc in valid_scatter_map.items():
                contains, info = sc.contains(event)
                if not contains:
                    continue

                indices = info.get("ind", [])
                if len(indices) == 0:
                    continue

                i = int(indices[0])
                offsets = sc.get_offsets()
                if i >= len(offsets):
                    continue

                x_plot, y_plot = offsets[i]
                x_vals = np.array(x_map.get(key, []), dtype=float, copy=True)
                y_vals = np.array(y_map.get(key, []), dtype=float, copy=True)
                x_val = float(x_vals[i]) if i < len(x_vals) else float(x_plot)
                y_val = float(y_vals[i]) if i < len(y_vals) else float(y_plot)

                annot.xy = (float(x_plot), float(y_plot))
                annot.set_text(
                    f"{labels.get(key, key)}\n"
                    f"x={x_val:.3f}\n"
                    f"y={y_val:.3f}"
                )
                annot.set_visible(True)
                show_annot = True
                break

            if not show_annot and annot.get_visible():
                annot.set_visible(False)

            canvas.draw_idle()

        cid = canvas.mpl_connect("motion_notify_event", on_move)
        self.hover_connections[canvas] = cid

    def _attach_ppi_hover(self, scatter_map, t, r_map, az_map, labels):
        valid_scatter_map = {k: v for k, v in scatter_map.items() if v is not None}
        if not valid_scatter_map:
            return

        first_scatter = next(iter(valid_scatter_map.values()))
        ax = first_scatter.axes
        canvas = ax.figure.canvas

        if canvas in self.hover_connections:
            try:
                canvas.mpl_disconnect(self.hover_connections[canvas])
            except Exception:
                pass
            self.hover_connections.pop(canvas, None)

        if canvas in self.hover_annotations:
            try:
                self.hover_annotations[canvas].remove()
            except Exception:
                pass
            self.hover_annotations.pop(canvas, None)

        annot = ax.annotate(
            "",
            xy=(0, 0),
            xytext=(10, 10),
            textcoords="offset points",
            bbox=dict(boxstyle="round", fc="yellow"),
            arrowprops=dict(arrowstyle="->"),
        )
        annot.set_visible(False)
        self.hover_annotations[canvas] = annot

        def on_move(event):
            if event.inaxes != ax:
                if annot.get_visible():
                    annot.set_visible(False)
                    canvas.draw_idle()
                return

            show_annot = False
            for key, sc in valid_scatter_map.items():
                contains, info = sc.contains(event)
                if not contains:
                    continue

                indices = info.get("ind", [])
                if len(indices) == 0:
                    continue

                idx = int(indices[0])
                offsets = sc.get_offsets()
                if idx >= len(offsets):
                    continue

                theta_val, radius_val = offsets[idx]
                r_vals = np.array(r_map.get(key, []), dtype=float, copy=True)
                az_vals = np.array(az_map.get(key, []), dtype=float, copy=True)
                t_val = idx
                r_text = float(r_vals[idx]) if idx < len(r_vals) else float(radius_val)
                az_text = float(az_vals[idx]) if idx < len(az_vals) else float(theta_val)

                annot.xy = (float(theta_val), float(radius_val))
                annot.set_text(
                    f"{labels.get(key, key)}"
                    f"\ntime={t_val}"
                    f"\nrange={r_text:.2f}"
                    f"\naz={az_text:.2f} deg"
                )
                annot.set_visible(True)
                show_annot = True
                break

            if not show_annot and annot.get_visible():
                annot.set_visible(False)

            canvas.draw_idle()

        cid = canvas.mpl_connect("motion_notify_event", on_move)
        self.hover_connections[canvas] = cid


    def toggle_pi_size(self):
        self.pi_size_expanded = not self.pi_size_expanded
        if self.pi_size_expanded:
            self.pi_card.configure(width=300, height=360)
            self.pi_canvas.configure(width=270, height=250)
            self.pi_expand_btn.configure(text="Compact")
        else:
            self.pi_card.configure(width=230, height=260)
            self.pi_canvas.configure(width=210, height=160)
            self.pi_expand_btn.configure(text="Expand")
    
    # def toggle_theme(self):

    #     if self.theme_switch.get() == 1:
    #         self.current_theme = "dark"
    #         bg_main = "#0f172a"
    #         bg_panel = "#111827"
    #         text = "white"
    #         switch_text = "🌙 Dark Mode"

    #     else:
    #         self.current_theme = "light"
    #         bg_main = "white"
    #         bg_panel = "#f1f5f9"
    #         text = "black"
    #         switch_text = "☀️ Light Mode"

    #     # ----------------------
    #     # SWITCH TEXT
    #     # ----------------------
    #     self.theme_switch.configure(
    #         text=switch_text,
    #         text_color=text
    #     )

    #     # ----------------------
    #     # MAIN WINDOW
    #     # ----------------------
    #     self.configure(fg_color=bg_main)

    #     # ----------------------
    #     # PANELS
    #     # ----------------------
    #     self.sidebar.configure(fg_color=bg_panel)
    #     self.right.configure(fg_color=bg_panel)
    #     self.main.configure(fg_color=bg_main)

    #     # ----------------------
    #     # RMSE CARD FIX 
    #     # ----------------------
    #     if hasattr(self, "rmse_card"):
    #         self.rmse_card.configure(
    #             fg_color="#1e293b" if self.current_theme == "dark" else "#e6f0ff"
    #         )

    #     # ----------------------
    #     # LABEL COLORS
    #     # ----------------------
    #     for widget in self.sidebar.winfo_children():
    #         if isinstance(widget, ctk.CTkLabel):
    #             widget.configure(text_color=text)

    #     for widget in self.right.winfo_children():
    #         if isinstance(widget, ctk.CTkLabel):
    #             widget.configure(text_color=text)

    #     # ----------------------
    #     # BUTTON COLORS (OPTIONAL BUT GOOD)
    #     # ----------------------
    #     for widget in self.sidebar.winfo_children():
    #         if isinstance(widget, ctk.CTkButton):
    #             widget.configure(
    #                 fg_color="#2563eb",
    #                 text_color="white"
    #             )

    #     # ----------------------
    #     # PLOT UPDATE
    #     # ----------------------
    #     self.apply_theme_to_plot()

    # ---------------- RUN ----------------
    def run_pipeline_ui(self):

        
        try:
            if not self.meas_path:
                raise ValueError("Error: missing measurements file.")

            if self.applied_state is None:
                raise ValueError("Apply Changes before running IMM.")

            cfg = self.applied_state
            self._set_status("Running IMM...")
            self.run_btn.configure(state="disabled")
            self.update_idletasks()

            # Force data reload every run (no stale dataset reuse).
            measurements_df = pd.read_csv(self.meas_path)
            # Normalize columns for tolerant display/preview
            measurements_df.columns = measurements_df.columns.str.strip().str.lower()
            # print(measurements_df.iloc[0])
            if self.gt_path:
                gt_df = pd.read_csv(self.gt_path)
                gt_df.columns = gt_df.columns.str.strip().str.lower()

            # =========================
            # RUN PIPELINE
            # =========================
            result = run_pipeline(
                meas_path=self.meas_path,
                gt_path=self.gt_path if self.gt_path else None,
                PI=cfg["PI"],
                num_cv=cfg["num_cv"],
                num_ca=cfg["num_ca"],
                num_ct=cfg["num_ct"],
                q_cv=cfg["q_cv"],
                q_ca=cfg["q_ca"],
                q_ct=cfg["q_ct"],
                meas_noise=cfg["meas_noise"],
                init_weights=cfg["init_weights"]
            )

            self.last_result = result

            # =========================
            # SAFE TIME AXIS
            # =========================
            t = np.arange(len(result.get("r_m", [])))

            # =========================
            # PPI PLOT
            # =========================
            self._clear_plot_cursors()
            self.ax_ppi.clear()
            if hasattr(self, "ax_plot"):
                self.ax_plot.clear()

            # Replot active view from fresh result so every run reflects new dataset.
            current_choice = self.plot_selector.get() if hasattr(self, "plot_selector") else "PPI"
            self.on_plot_selected(current_choice)

            # METRICS UPDATE (RMSE or Innovation)

            if result.get("r_gt") is not None:
                # -------- RMSE (GT available) --------
                self.rmse_label.configure(text=self._fmt_rmse_value(result, "overall_rmse"))
                self.rmse_range.configure(text=self._fmt_rmse_value(result, "rmse_range", "range_rmse"))
                self.rmse_az.configure(text=f"{self._fmt_rmse_value_deg(result, 'rmse_az', 'azimuth_rmse')}°")
                self.rmse_el.configure(text=f"{self._fmt_rmse_value_deg(result, 'rmse_el', 'elevation_rmse')}°")

            else:
                # -------- NO GT → RMSE N/A --------
                self.rmse_label.configure(text="--")
                self.rmse_range.configure(text="--")
                self.rmse_az.configure(text="--°")
                self.rmse_el.configure(text="--°")

            self._update_rmse_card_layout()

            # FINAL UI STATE
            if result.get("r_gt") is None:
                self._set_status("Completed (No Ground Truth)")
            else:
                self._set_status("Completed")

            # Force refresh so reruns and dataset changes render immediately.
            self.canvas_ppi.draw_idle()
            if hasattr(self, "canvas_plot"):
                self.canvas_plot.draw_idle()
            self.run_btn.configure(state="normal")

        except Exception as e:
            self._set_status(str(e))
            self.run_btn.configure(state="normal" if self.applied_state is not None else "disabled")
            messagebox.showerror("Error", str(e))

    def _fmt_rmse_value(self, result, *keys):
        try:
            value = None
            for key in keys:
                if key in result:
                    value = result.get(key)
                    if value is not None:
                        break
            if value is None:
                return "--"
            return f"{float(value):.2f}"
        except Exception:
            return "--"

    def _fmt_rmse_value_deg(self, result, *keys):
        try:
            value = None
            for key in keys:
                if key in result:
                    value = result.get(key)
                    if value is not None:
                        break
            if value is None:
                return "--"
            return f"{np.degrees(float(value)):.2f}"
        except Exception:
            return "--"

    def update_all_plots(self, result):
        def _az_to_deg(values):
            values = np.array(values, dtype=float, copy=True)
            if values.size == 0:
                return values
            if np.nanmax(np.abs(values)) > (2 * np.pi + 1e-6):
                return values
            return np.degrees(values)

        r_gt_raw = result.get("r_gt")
        az_gt_raw = result.get("az_gt")
        el_gt_raw = result.get("elv_gt")

        t = np.arange(len(result["r_m"]))
        r_gt = np.array(r_gt_raw, dtype=float, copy=True) if r_gt_raw is not None else None
        az_gt = np.array(az_gt_raw, dtype=float, copy=True) if az_gt_raw is not None else None
        el_gt = np.array(el_gt_raw, dtype=float, copy=True) if el_gt_raw is not None else None
        r_m = np.array(result["r_m"], dtype=float, copy=True)
        az_m = np.array(result["az_m"], dtype=float, copy=True)
        el_m = np.array(result.get("elv_m", []), dtype=float, copy=True)
        r_f = np.array(result["r_f"], dtype=float, copy=True)
        az_f = np.array(result["az_f"], dtype=float, copy=True)
        el_f = np.array(result.get("elv_f", []), dtype=float, copy=True)
        r_p = np.array(result.get("r_p", []), dtype=float, copy=True)
        az_p = np.array(result.get("az_p", []), dtype=float, copy=True)

        self._clear_all_plots()

        ppi_sc = plot_ppi(
            self.ax_ppi,
            r_gt,
            az_gt,
            r_m,
            az_m,
            r_f,
            az_f,
            r_p=r_p,
            az_p=az_p,
        )
        self.canvas_ppi.draw_idle()
        t_pred = np.arange(len(r_p))
        self._attach_ppi_hover(
            {
                "gt": ppi_sc["gt"],
                "meas": ppi_sc["meas"],
                "est": ppi_sc["est"],
                "pred": ppi_sc["pred"]
            },
            t,
            {
                "gt": r_gt if r_gt is not None else [],
                "meas": r_m,
                "est": r_f,
                "pred": r_p
            },
            {
                "gt": _az_to_deg(az_gt) if az_gt is not None else [],
                "meas": _az_to_deg(az_m),
                "est": _az_to_deg(az_f),
                "pred": _az_to_deg(az_p)
            },
            {
                "gt": "Ground Truth",
                "meas": "Measurements",
                "est": "Estimates",
                "pred": "Prediction"
            }
        )

        rt_sc = plot_range_time(self.ax_rt, t, r_gt, r_m, r_f, r_p=r_p)
        self.canvas_rt.draw_idle()
        self._attach_time_value_hover(
            {
                "gt": rt_sc["gt"],
                "meas": rt_sc["meas"],
                "est": rt_sc["est"],
                "pred": rt_sc["pred"],
            },
            {
                "gt": t,
                "meas": t,
                "est": t,
                "pred": t_pred,
            },
            {
                "gt": r_gt if r_gt is not None else [],
                "meas": r_m,
                "est": r_f,
                "pred": r_p,
            },
            {
                "gt": "Ground Truth",
                "meas": "Measurements",
                "est": "Estimates",
                "pred": "Prediction",
            }
        )

        azt_sc = plot_az_time(self.ax_azt, t, az_gt, az_m, az_f, az_p=az_p)
        self.canvas_azt.draw_idle()
        self._attach_time_value_hover(
            {
                "gt": azt_sc["gt"],
                "meas": azt_sc["meas"],
                "est": azt_sc["est"],
                "pred": azt_sc["pred"],
            },
            {
                "gt": t,
                "meas": t,
                "est": t,
                "pred": t_pred,
            },
            {
                "gt": az_gt if az_gt is not None else [],
                "meas": az_m,
                "est": az_f,
                "pred": az_p,
            },
            {
                "gt": "Ground Truth",
                "meas": "Measurements",
                "est": "Estimates",
                "pred": "Prediction",
            }
        )

        if el_f is not None and len(el_f) > 0:

            el_p = np.array(result.get("elv_p", []), dtype=float, copy=True)

            # fallback: if prediction not available, use estimate
            if len(el_p) == 0:
                el_p = el_f.copy()

            n = min(len(t), len(el_f))
            t_el = t[:n]
            el_f = el_f[:n]

            if el_gt is not None:
                el_gt = el_gt[:n]
            if len(el_m) > 0:
                el_m = el_m[:n]

            if el_p is not None:
                el_p = el_p[:n]

            # =========================
            # EL-TIME PLOT
            # =========================
            el_f = np.nan_to_num(el_f, nan=0.0)
            el_p = np.nan_to_num(el_p, nan=0.0) if el_p is not None else None

            el_sc = plot_el_time(self.ax_elt, t_el, el_gt, el_m, el_f, el_p=el_p)
            self.canvas_elt.draw_idle()

            el_pred_time = t_el if el_p is not None else np.array([])

            self._attach_time_value_hover(
                {
                    "gt": el_sc["gt"],
                    "meas": el_sc["meas"],
                    "est": el_sc["est"],
                    "pred": el_sc["pred"],
                },
                {
                "gt": t_el,
                "meas": t_el,
                "est": t_el,
                "pred": el_pred_time,
                },
                {
                    "gt": el_gt,
                    "meas": el_m,
                    "est": el_f,
                    "pred": el_p if el_p is not None else [],
                },
                {
                    "gt": "Ground Truth",
                    "meas": "Measurements",
                    "est": "Estimates",
                    "pred": "Prediction",
                }
            )

            # =========================
            # AZ-EL PLOT
            # =========================
            azel_sc = plot_az_el(
                self.ax_azel,
                az_gt, el_gt,
                az_m, el_m,
                az_f, el_f,
                az_p=az_p,
                el_p=el_p
            )
            self.canvas_azel.draw_idle()

            self._attach_time_value_hover(
                {
                    "gt": azel_sc["gt"],
                    "meas": azel_sc["meas"],
                    "est": azel_sc["est"],
                    "pred": azel_sc["pred"],
                },
                {
                    "gt": az_gt,
                    "meas": az_m,
                    "est": az_f,
                    "pred": az_p if len(az_p) > 0 else [],
                },
                {
                    "gt": el_gt,
                    "meas": el_m,
                    "est": el_f,
                    "pred": el_p if el_p is not None else [],
                },
                {
                    "gt": "Ground Truth (Az-El)",
                    "meas": "Measurements (Az-El)",
                    "est": "Estimates (Az-El)",
                    "pred": "Prediction (Az-El)",
                }
            )

        else:
            print("Elevation arrays unavailable. Skipping elevation-based prediction plots.")

if __name__ == "__main__":
    app = App()
    app.mainloop()