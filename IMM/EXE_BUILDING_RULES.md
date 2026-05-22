# EXE building rules (PyInstaller)

Steps to build the Windows EXE for this project.

Prerequisites
- Use a Python virtual environment with the project dependencies installed.
- Install PyInstaller:

```powershell
pip install pyinstaller
```

Quick (simple) command
- Builds `run_imm.py` as a one-file GUI EXE, but will NOT automatically include other folders:

```powershell
pyinstaller --clean --onefile --windowed run_imm.py
```

If your EXE must include project folders (recommended)
- Use the full command (this is the one that worked for us):

```powershell
pyinstaller --clean --onefile --windowed run_imm.py --paths=. \
  --collect-all gui --collect-all pipeline --collect-all codes \
  --hidden-import matplotlib.backends.backend_tkagg
```

Notes
- `--collect-all <package>` bundles package data (useful for local packages like `gui`, `pipeline`, `codes`).
- `--paths=.` helps PyInstaller find local packages/modules in the repo root.
- On Windows, to include arbitrary folders you can also use `--add-data "SRC;DEST"` (source;dest) instead of `--collect-all`.
- If you see missing-module errors, add `--hidden-import modulename` for each missing module.
- For large datasets, prefer `--onedir` (omit `--onefile`) and ship `data/` separately to avoid huge single-file bundles.

Where the EXE appears
- After success: check `dist/` — e.g. `dist\IMM_app.exe` (or `dist\run_imm\run_imm.exe` when using `--onedir`).

Common fixes
- Missing GUI backend (matplotlib/tk): add `--hidden-import matplotlib.backends.backend_tkagg`.
- If resources (images, CSVs) are not found at runtime, add them with `--add-data` or use `--collect-all` for the package that distributes them.
