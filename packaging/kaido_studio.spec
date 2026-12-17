# -*- mode: python ; coding: utf-8 -*-
"""Reproducible PyInstaller spec for KAIDO Interactive Creative Studio (Windows x64)."""

from __future__ import annotations

import os
from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

PROJECT_ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
ENTRY_SCRIPT = os.path.join(PROJECT_ROOT, "main.py")
ICON_PATH = os.path.join(PROJECT_ROOT, "packaging", "kaido_icon.ico")

datas = [
    (os.path.join(PROJECT_ROOT, "assets", "app-icon.png"), "assets"),
    (ICON_PATH, "packaging"),
]
datas += collect_data_files("mediapipe")
datas += collect_data_files("cv2")

binaries = []
binaries += collect_dynamic_libs("mediapipe")

hiddenimports = [
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtWidgets",
    "PySide6.QtSvg",
    "mediapipe.python.solutions.hands",
    "winsound",
]
hiddenimports += collect_submodules("kaido_studio")

block_cipher = None

a = Analysis(
    [ENTRY_SCRIPT],
    pathex=[PROJECT_ROOT, os.path.join(PROJECT_ROOT, "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter"],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="KaidoCreativeStudio",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon=ICON_PATH if os.path.isfile(ICON_PATH) else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="KaidoCreativeStudio",
)
