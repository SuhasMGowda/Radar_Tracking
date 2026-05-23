````md
# KFFLSTM-Based Radar Tracking System

A hybrid radar trajectory tracking framework integrating **Differentiable Kalman Filtering** with **LSTM-based adaptive learning** for accurate target state estimation under noisy and nonlinear radar measurement conditions.

Developed during a Project Internship at **LRDE, DRDO**, the system focuses on adaptive radar tracking, covariance learning, nonlinear trajectory estimation, and real-time trajectory visualization.

---

# Repository

GitHub Repository:  
https://github.com/SuhasMGowda/Radar_Tracking

---

# Features

- Hybrid KFFLSTM-based radar tracking framework
- Adaptive learning of state transition and covariance matrices
- Differentiable Kalman Filter implementation using PyTorch
- Support for linear and nonlinear radar trajectories
- Real-time PPI and trajectory visualization
- RMSE-based trajectory estimation evaluation
- PyQt-based interactive GUI
- Executable deployment support using PyInstaller

---

# System Architecture

The proposed architecture combines deep learning-based temporal learning with differentiable Kalman Filtering for adaptive radar trajectory estimation.

## Architecture Workflow

```text
0. Training Framework
        ↓
1. Radar Measurements
        ↓
2. Preprocessing & Normalization
        ↓
3. Sequence Window Generation
        ↓
4. LSTM-A → Learns State Transition Matrix (A)

5. LSTM-Q → Learns Process Noise Covariance Matrix (Q)

6. LSTM-R → Learns Measurement Noise Covariance Matrix (R)
        ↓
7. Differentiable Kalman Filter
        ↓
8. State to Spherical Conversion
        ↓
9. Filtered Radar State Output
````

---

# Architecture Explanation

## 0. Training Framework

The system is trained using sequential radar trajectory datasets containing noisy measurements. Training optimizes the LSTM modules and differentiable Kalman Filter jointly for adaptive state estimation.

---

## 1. Radar Measurements

The system accepts radar measurements containing:

* Range
* Azimuth
* Elevation
* Time sequence information

Synthetic linear, nonlinear spiral, and maneuvering trajectories were used for evaluation.

---

## 2. Preprocessing & Normalization

Radar measurements are:

* normalized
* cleaned
* converted into sequential windows
* prepared for temporal learning

This stage improves convergence stability and prediction consistency.

---

## 3. Sequence Window Generation

Sliding-window based sequential samples are generated from radar trajectories for temporal feature extraction and LSTM learning.

---

## 4. LSTM-A Module

The **LSTM-A** module dynamically learns the **state transition matrix (A)** directly from sequential radar trajectory data.

---

## 5. LSTM-Q Module

The **LSTM-Q** module adaptively estimates the **process noise covariance matrix (Q)** for stable prediction under varying target motion conditions.

---

## 6. LSTM-R Module

The **LSTM-R** module learns the **measurement noise covariance matrix (R)** from noisy radar observations.

---

## 7. Differentiable Kalman Filter

The learned A, Q, and R matrices are integrated into a differentiable Kalman Filter implemented using PyTorch.

The filter performs:

* prediction
* correction/update
* adaptive trajectory estimation

for real-time radar tracking.

---

## 8. State to Spherical Conversion

Filtered Cartesian state estimates are converted back into spherical radar coordinates for radar visualization and tracking analysis.

---

## 9. Filtered Radar State Output

The final filtered trajectory outputs are visualized using:

* PPI plots
* Range-Time plots
* Azimuth-Time plots
* Elevation-Time plots
* Azimuth-Elevation plots

---

# Comparative Performance

| Trajectory Type   | IMM RMSE | KFFLSTM RMSE |
| ----------------- | -------- | ------------ |
| Linear Trajectory | 41.63    | 48.23        |
| Nonlinear Spiral  | 19.92    | 15.15        |
| Helicopter/Drone  | 21.48    | 15.48        |

## Observation

* IMM performs better for simple linear trajectories.
* KFFLSTM performs significantly better for nonlinear and maneuvering trajectories.
* Adaptive covariance learning improves nonlinear tracking stability.
* Average inference delay observed: ~10–13 ms per step.

---

# Training Parameters

| Parameter               | Value |
| ----------------------- | ----- |
| Learning Rate           | 10^-3 |
| Epochs                  | 50    |
| Batch Size              | 36    |
| Chunk Size              | 50    |
| Early Stopping Patience | 5     |

Parameters were finalized experimentally using:

* RMSE reduction
* convergence stability
* prediction smoothness
* nonlinear trajectory tracking performance

---

# Technologies Used

* Python
* PyTorch
* PyQt5
* NumPy
* Pandas
* Matplotlib
* Git
* PyInstaller

---

# Project Structure

```text
Radar_Tracking/
│
├── GUI/
│
├── backend/
│   ├── kalman_filter.py
│   ├── lstm_modules.py
│   ├── model_backend.py
│   ├── train_backend.py
│   ├── radar_io.py
│   ├── plots.py
│   └── workers.py
│
├── Results/
│   └── checkpoints/
│
├── app.py
├── requirements.txt
└── style.qss
```

---

# Installation

```bash
git clone https://github.com/SuhasMGowda/Radar_Tracking.git

cd Radar_Tracking

pip install -r requirements.txt
```

---

# Run the Application

```bash
python app.py
```

---

# Results

The KFFLSTM framework achieved:

* stable radar trajectory estimation
* adaptive covariance learning
* improved nonlinear tracking performance
* real-time trajectory visualization

Experimental analysis showed that:

* IMM performed better for simple linear motion
* KFFLSTM performed better for nonlinear and maneuvering trajectories

---

# Future Improvements

* Multi-target radar tracking
* GPU acceleration optimization
* Real radar sensor integration
* Online adaptive learning
* Transformer-based motion learning architectures

---

# Acknowledgement

Developed during Project Internship at:

**LRDE, DRDO – Bengaluru**

Guided by:

* Pravin Choudhary (Technical Officer)
* Rajani P (Scientist F)

---

# License

This project is intended for academic and research purposes only.

```
```
