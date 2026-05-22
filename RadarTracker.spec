# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_dynamic_libs

binaries = []
binaries += collect_dynamic_libs('shiboken6')


a = Analysis(
    ['KFFLSTM\\GUI\\app.py'],
    pathex=['KFFLSTM\\GUI'],
    binaries=binaries,
    datas=[('KFFLSTM\\GUI\\style.qss', '.'), ('KFFLSTM\\Source_Code', 'Source_Code')],
    hiddenimports=['matplotlib.backends.backend_qtagg'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=['KFFLSTM\\GUI\\pyi_rth_qt_dlls.py'],
    excludes=['PyQt5', 'PyQtWebEngine', 'PyQt6', 'PySide2', 'PySide6.QtWebEngineCore', 'PySide6.QtWebEngineWidgets', 'cv2', 'tensorflow', 'transformers', 'torchvision', 'torchaudio', 'timm', 'sklearn', 'nltk', 'IPython', 'pandas', 'pyarrow', 'plotly', 'sqlalchemy', 'lxml'],
    noarchive=False,
    optimize=0,
)
a.binaries = [
    item
    for item in a.binaries
    if item[0].lower() not in {"icuuc.dll", "icudt78.dll"}
]
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='RadarTracker',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='RadarTracker',
)
