# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller Spec File для LebedevZai Heritage Restore v10.0
============================================================

Этот файл конфигурации используется PyInstaller для сборки
приложения в исполняемый файл.

Использование:
    pyinstaller build.spec

Для редактирования параметров сборки измените переменные
в блоке Analysis и EXE ниже.
"""

import os
import sys
from pathlib import Path

# ============================================================
# КОНФИГУРАЦИЯ
# ============================================================

APP_NAME = 'HeritageRestore'
APP_VERSION = '10.0'
MAIN_SCRIPT = 'src/main.py'

# Пути
project_root = os.path.dirname(os.path.abspath(SPECPATH))
dist_path = os.path.join(project_root, 'dist')
build_path = os.path.join(project_root, 'build')

# Директории с данными
data_dirs = ['models', 'config', 'assets']

# Скрытые импорты (модули, которые PyInstaller может пропустить)
hidden_imports = [
    # ONNX Runtime
    'onnxruntime',
    'onnxruntime.capi.onnxruntime_pybind11_state',

    # OpenCV
    'cv2',
    'cv2.cv2',

    # NumPy
    'numpy',
    'numpy.core',

    # PIL / Pillow
    'PIL',
    'PIL.Image',
    'PIL._imagingtk',

    # CustomTkinter
    'customtkinter',
    'customtkinter.windows',

    # Tkinter
    'tkinter',
    'tkinter.filedialog',
    'tkinter.messagebox',
    'tkinter.constants',

    # Загрузчик моделей
    'model_downloader',

    # Дополнительные
    'json',
    'hashlib',
    'logging',
    'threading',
    'queue',
    'concurrent.futures',
]

# Исключения (модули, которые не нужны)
excludes = [
    'matplotlib',
    'scipy',
    'pandas',
    'jupyter',
    'IPython',
    'pytest',
    'sphinx',
]

# ============================================================
# СБОР ДАННЫХ
# ============================================================

def collect_data_files():
    """Собирает файлы данных для включения в сборку"""
    datas = []

    for data_dir in data_dirs:
        dir_path = os.path.join(project_root, data_dir)
        if os.path.exists(dir_path):
            datas.append((dir_path, data_dir))

    # CustomTkinter данные
    try:
        import customtkinter
        ctk_path = os.path.dirname(customtkinter.__file__)
        datas.append((os.path.join(ctk_path, 'assets'), 'customtkinter/assets'))
    except ImportError:
        pass

    return datas


def collect_hidden_imports():
    """Возвращает список скрытых импортов"""
    return hidden_imports


# ============================================================
# ANALYSIS
# ============================================================

a = Analysis(
    [MAIN_SCRIPT],

    pathex=[project_root],

    binaries=[],

    datas=collect_data_files(),

    hiddenimports=collect_hidden_imports(),

    hookspath=[],
    hooksconfig={},

    runtime_hooks=[],

    excludes=excludes,

    win_no_prefer_redirects=False,
    win_private_assemblies=False,

    cipher=None,

    noarchive=False,
)

# ============================================================
# PYZ (Python архив)
# ============================================================

pyz = PYZ(
    a.pure,
    a.zipped_data,
    cipher=None,
)

# ============================================================
# EXE (Исполняемый файл)
# ============================================================

exe = EXE(
    pyz,

    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,

    [],
    name=f'{APP_NAME}_v{APP_VERSION}',

    debug=False,

    bootloader_ignore_signals=False,

    strip=False,

    upx=False,
    upx_exclude=[],

    runtime_tmpdir=None,

    console=False,  # Без консоли

    disable_windowed_traceback=False,

    argv_emulation=False,

    target_arch=None,

    codesign_identity=None,

    entitlements_file=None,

    # Иконка (если есть)
    icon='assets/icon.ico' if os.path.exists('assets/icon.ico') else None,

    version='version_info.txt' if os.path.exists('version_info.txt') else None,
)

# ============================================================
# COLLECT (для режима --onedir)
# ============================================================

# Раскомментируйте для создания директории вместо одного файла:

# exe = EXE(
#     pyz,
#     a.scripts,
#     [],
#     exclude_binaries=True,
#     name=f'{APP_NAME}_v{APP_VERSION}',
#     debug=False,
#     bootloader_ignore_signals=False,
#     strip=False,
#     upx=True,
#     console=False,
#     icon='assets/icon.ico' if os.path.exists('assets/icon.ico') else None,
# )
#
# coll = COLLECT(
#     exe,
#     a.binaries,
#     a.datas,
#     strip=False,
#     upx=True,
#     upx_exclude=[],
#     name=f'{APP_NAME}_v{APP_VERSION}',
# )
