from __future__ import annotations

import os
import sys
from ctypes import WinDLL


if getattr(sys, "frozen", False):
    bundled_root = getattr(sys, "_MEIPASS", "")
    dll_dirs = [
        os.path.join(bundled_root, "PySide6"),
        os.path.join(bundled_root, "shiboken6"),
    ]
    existing_dirs = [path for path in dll_dirs if os.path.isdir(path)]
    if existing_dirs:
        os.environ["PATH"] = os.pathsep.join(existing_dirs) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            for path in existing_dirs:
                os.add_dll_directory(path)
        for dll_name in (
            "MSVCP140.dll",
            "MSVCP140_1.dll",
            "MSVCP140_2.dll",
            "VCRUNTIME140.dll",
            "VCRUNTIME140_1.dll",
        ):
            dll_path = os.path.join(dll_dirs[0], dll_name)
            if os.path.exists(dll_path):
                WinDLL(dll_path)
