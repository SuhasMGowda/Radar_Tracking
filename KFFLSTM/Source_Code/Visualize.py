import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import numpy as np

# --- Configuration ---
folder_meas = r'C:\Users\ACER\Desktop\Suhas\DRDO\Radar_Tracking\KFFLSTM\Data\Test\Measurements'
folder_true = r'C:\Users\ACER\Desktop\Suhas\DRDO\Radar_Tracking\KFFLSTM\Data\Test\Ground_Truth'
filename = 'drone_00045.csv'  # Example filename to visualize

def spherical_to_cartesian(range_val, azimuth_rad, elevation_rad):
    """
    Convert spherical coordinates to Cartesian (x, y, z).
    
    Args:
        range_val: Distance from origin (meters)
        azimuth_rad: Horizontal angle in radians
        elevation_rad: Vertical angle in radians
    
    Returns:
        x, y, z in Cartesian coordinates
    """
    x = range_val * np.cos(elevation_rad) * np.cos(azimuth_rad)
    y = range_val * np.cos(elevation_rad) * np.sin(azimuth_rad)
    z = range_val * np.sin(elevation_rad)
    
    return x, y, z

def visualize_radar_data(filename):
    path_meas = os.path.join(folder_meas, filename)
    path_true = os.path.join(folder_true, filename)

    if not (os.path.exists(path_meas) and os.path.exists(path_true)):
        print(f"Error: Could not find {filename} in both folders.")
        return

    df_meas = pd.read_csv(path_meas)
    df_true = pd.read_csv(path_true)

    # Convert spherical to Cartesian for 3D visualization
    x_true, y_true, z_true = spherical_to_cartesian(
        df_true['range'].values,
        df_true['azimuth'].values,
        df_true['elevation'].values
    )
    
    x_meas, y_meas, z_meas = spherical_to_cartesian(
        df_meas['range'].values,
        df_meas['azimuth'].values,
        df_meas['elevation'].values
    )

    # Create subplots: 3D trajectory + 3 time-series plots
    fig = make_subplots(
        rows=2, cols=2,
        specs=[
            [{'type': 'scatter3d', 'rowspan': 2}, {'type': 'xy'}],
            [None, {'type': 'xy'}]
        ],
        subplot_titles=(
            '3D Trajectory (Converted from Spherical)',
            'Range vs Time',
            'Azimuth & Elevation vs Time'
        ),
        vertical_spacing=0.12,
        horizontal_spacing=0.1
    )

    # ===== 3D TRAJECTORY PLOT =====
    # True Path
    fig.add_trace(go.Scatter3d(
        x=x_true, y=y_true, z=z_true,
        mode='lines',
        name='True Path',
        line=dict(color='green', width=4),
        legendgroup='3d'
    ), row=1, col=1)

    # Measurements
    fig.add_trace(go.Scatter3d(
        x=x_meas, y=y_meas, z=z_meas,
        mode='markers',
        name='Measurements',
        marker=dict(size=2, color='red', opacity=0.4),
        legendgroup='3d'
    ), row=1, col=1)

    # START point
    fig.add_trace(go.Scatter3d(
        x=[x_true[0]], y=[y_true[0]], z=[z_true[0]],
        mode='markers+text',
        name='START',
        text=["START"],
        textposition="top center",
        marker=dict(size=8, color='blue', symbol='diamond'),
        legendgroup='3d'
    ), row=1, col=1)

    # END point
    fig.add_trace(go.Scatter3d(
        x=[x_true[-1]], y=[y_true[-1]], z=[z_true[-1]],
        mode='markers+text',
        name='END',
        text=["END"],
        textposition="top center",
        marker=dict(size=8, color='black', symbol='square'),
        legendgroup='3d'
    ), row=1, col=1)

    # ===== RANGE vs TIME =====
    fig.add_trace(go.Scatter(
        x=df_true['time'], y=df_true['range'],
        mode='lines',
        name='True Range',
        line=dict(color='green', width=2),
        legendgroup='range'
    ), row=1, col=2)

    fig.add_trace(go.Scatter(
        x=df_meas['time'], y=df_meas['range'],
        mode='markers',
        name='Measured Range',
        marker=dict(size=3, color='red', opacity=0.5),
        legendgroup='range'
    ), row=1, col=2)

    # ===== AZIMUTH & ELEVATION vs TIME =====
    fig.add_trace(go.Scatter(
        x=df_true['time'], y=df_true['azimuth'],
        mode='lines',
        name='True Azimuth',
        line=dict(color='blue', width=2),
        legendgroup='angles'
    ), row=2, col=2)

    fig.add_trace(go.Scatter(
        x=df_meas['time'], y=df_meas['azimuth'],
        mode='markers',
        name='Measured Azimuth',
        marker=dict(size=3, color='cyan', opacity=0.5),
        legendgroup='angles'
    ), row=2, col=2)

    fig.add_trace(go.Scatter(
        x=df_true['time'], y=df_true['elevation'],
        mode='lines',
        name='True Elevation',
        line=dict(color='orange', width=2),
        legendgroup='angles'
    ), row=2, col=2)

    fig.add_trace(go.Scatter(
        x=df_meas['time'], y=df_meas['elevation'],
        mode='markers',
        name='Measured Elevation',
        marker=dict(size=3, color='yellow', opacity=0.5),
        legendgroup='angles'
    ), row=2, col=2)

    # Update 3D scene
    fig.update_scenes(
        xaxis_title='X (m)',
        yaxis_title='Y (m)',
        zaxis_title='Z (m)',
        aspectmode='data'
    )

    # Update 2D axes
    fig.update_xaxes(title_text="Time (s)", row=1, col=2)
    fig.update_yaxes(title_text="Range (m)", row=1, col=2)
    
    fig.update_xaxes(title_text="Time (s)", row=2, col=2)
    fig.update_yaxes(title_text="Angle (radians)", row=2, col=2)

    # Overall layout
    fig.update_layout(
        title=f"Radar Tracking Visualization: {filename}",
        height=800,
        showlegend=True,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="right",
            x=0.99,
            bgcolor="rgba(255, 255, 255, 0.8)"
        )
    )

    fig.show()

# Alternative: Simple time-series only visualization
def visualize_timeseries_only(filename):
    path_meas = os.path.join(folder_meas, filename)
    path_true = os.path.join(folder_true, filename)

    if not (os.path.exists(path_meas) and os.path.exists(path_true)):
        print(f"Error: Could not find {filename} in both folders.")
        return

    df_meas = pd.read_csv(path_meas)
    df_true = pd.read_csv(path_true)

    # Create 3 separate subplots
    fig = make_subplots(
        rows=3, cols=1,
        subplot_titles=('Range vs Time', 'Azimuth vs Time', 'Elevation vs Time'),
        vertical_spacing=0.08
    )

    # Range
    fig.add_trace(go.Scatter(
        x=df_true['time'], y=df_true['range'],
        mode='lines', name='True Range',
        line=dict(color='green', width=2)
    ), row=1, col=1)
    
    fig.add_trace(go.Scatter(
        x=df_meas['time'], y=df_meas['range'],
        mode='markers', name='Measured Range',
        marker=dict(size=3, color='red', opacity=0.5)
    ), row=1, col=1)

    # Azimuth
    fig.add_trace(go.Scatter(
        x=df_true['time'], y=df_true['azimuth'],
        mode='lines', name='True Azimuth',
        line=dict(color='blue', width=2)
    ), row=2, col=1)
    
    fig.add_trace(go.Scatter(
        x=df_meas['time'], y=df_meas['azimuth'],
        mode='markers', name='Measured Azimuth',
        marker=dict(size=3, color='cyan', opacity=0.5)
    ), row=2, col=1)

    # Elevation
    fig.add_trace(go.Scatter(
        x=df_true['time'], y=df_true['elevation'],
        mode='lines', name='True Elevation',
        line=dict(color='orange', width=2)
    ), row=3, col=1)
    
    fig.add_trace(go.Scatter(
        x=df_meas['time'], y=df_meas['elevation'],
        mode='markers', name='Measured Elevation',
        marker=dict(size=3, color='yellow', opacity=0.5)
    ), row=3, col=1)

    # Update axes
    fig.update_xaxes(title_text="Time (s)", row=3, col=1)
    fig.update_yaxes(title_text="Range (m)", row=1, col=1)
    fig.update_yaxes(title_text="Azimuth (rad)", row=2, col=1)
    fig.update_yaxes(title_text="Elevation (rad)", row=3, col=1)

    fig.update_layout(
        title=f"Radar Measurements: {filename}",
        height=900,
        showlegend=True
    )

    fig.show()

# Run the visualization
visualize_radar_data(filename)

# Uncomment to use the time-series only version:
# visualize_timeseries_only(filename)
