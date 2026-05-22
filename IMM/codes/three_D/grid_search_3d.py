import sys
import os
import numpy as np
import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import plotly.graph_objects as go
from codes.three_D.imm_runner_3D import run_imm_3D

# Allow imports from IMM root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

best_rmse = np.inf
best_combo = None

results = []
count = 0

# --- GRID SEARCH (1000 combinations) ---
for num_cv in range(1, 11):
    for num_ca in range(1, 11):
        for num_ct in range(1, 11):

            rmse = run_imm_3D(num_cv, num_ca, num_ct)

            count += 1

            results.append({
                "CV": num_cv,
                "CA": num_ca,
                "CT": num_ct,
                "RMSE": rmse
            })

            if rmse < best_rmse:
                best_rmse = rmse
                best_combo = (num_cv, num_ca, num_ct)

            if count % 20 == 0:
                print(f"Run {count:4d} | CV={num_cv} CA={num_ca} CT={num_ct} | RMSE={rmse:.4f} | Best RMSE={best_rmse:.4f}")

# --- Save results for later analysis ---
df = pd.DataFrame(results)

os.makedirs("IMM/outputs", exist_ok=True)

df.to_csv("IMM/outputs/grid_search_results_3d.csv", index=False)

print("Results saved to IMM/outputs/grid_search_results_3d.csv")

print("\n==============================")
print("BEST RESULT FOUND")
print("==============================")
print("Best RMSE:", best_rmse)
print("Best Combination (CV, CA, CT):", best_combo)

# --- Interactive Visualization ---

rmse, true_pos, estimates, measurements = run_imm_3D(*best_combo, seed=42)

fig = go.Figure()

# True trajectory
fig.add_trace(go.Scatter3d(
    x=true_pos[:,0],
    y=true_pos[:,1],
    z=true_pos[:,2],
    mode='lines',
    line=dict(color='lime', width=5),
    name='True Trajectory'
))

# IMM estimated trajectory
fig.add_trace(go.Scatter3d(
    x=estimates[:,0],
    y=estimates[:,1],
    z=estimates[:,2],
    mode='lines',
    line=dict(color='red', width=4),
    name='IMM Estimate'
))

# Measurements
fig.add_trace(go.Scatter3d(
    x=measurements[:,0],
    y=measurements[:,1],
    z=measurements[:,2],
    mode='markers',
    marker=dict(size=2, color='blue'),
    name='Measurements'
))

fig.add_trace(go.Scatter3d(
    x=[true_pos[0,0]], y=[true_pos[0,1]], z=[true_pos[0,2]],
    mode='markers',
    marker=dict(size=6, color='yellow'),
    name='Start'
))

fig.add_trace(go.Scatter3d(
    x=[true_pos[-1,0]], y=[true_pos[-1,1]], z=[true_pos[-1,2]],
    mode='markers',
    marker=dict(size=6, color='white'),
    name='End'
))

fig.update_layout(
    template="plotly_dark",
    title=f"IMM 3D Target Tracking (RMSE = {rmse:.2f})",
    scene=dict(
        xaxis_title="X (m)",
        yaxis_title="Y (m)",
        zaxis_title="Z (m)",
        aspectmode="data"
    )
)

# Save to outputs folder
output_path = "outputs/imm_tracking_trajectory.html"
fig.write_html(output_path)

print(f"Trajectory visualization saved -> {output_path}")

fig.show()