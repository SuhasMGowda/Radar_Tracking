# KFFLSTM GUI

Desktop GUI for KFFLSTM using spherical radar CSV schema:

- `time`
- `range`
- `azimuth`
- `elevation`

## Run

```powershell
cd KFFLSTM\GUI
python -m pip install -r requirements.txt
python app.py
```

## Features

- IMM/KFLSTM switch (IMM placeholder)
- Model `.pt` selection for inference
- Measurement / ground-truth CSV import for run
- Training from measurement + ground-truth folders
- Train hyperparameters:
  - Epochs
  - Learning Rate
  - Batch Size
  - Chunk Size
  - Early Stop Patience
- Plot tabs:
  - PPI
  - Range Vs Time
  - Azm vs Elv
  - Azm vs Time
  - Elv vs Time
- Metrics:
  - Overall RMSE
  - Range RMSE
  - Azm RMSE
  - Elv RMSE
