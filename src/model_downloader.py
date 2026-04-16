# -*- coding: utf-8 -*-
"""
Автозагрузка ONNX-моделей с Hugging Face (одна кнопка для пользователя).
Проверенные веса, совместимые с пайплайном Heritage Restore.
"""

from __future__ import annotations

import ssl
import sys
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple


def get_models_install_root() -> Path:
    """Каталог установки models/ (рядом с .exe или корень проекта)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class _ModelFile:
    """Описание одного файла для загрузки."""

    rel_path: str  # относительно models/, например gfpgan/GFPGAN_1.4.onnx
    url: str
    title: str


# Порядок: мелкие файлы первыми — быстрее виден прогресс.
# Real-ESRGAN x4: ветка main у qualcomm часто недоступна — закреплённый коммит.
_MANIFEST: Tuple[_ModelFile, ...] = (
    _ModelFile(
        "detection/2d106det.onnx",
        "https://huggingface.co/typhoon01/aux_models/resolve/main/2d106det.onnx",
        "Лендмарки 2d106",
    ),
    _ModelFile(
        "detection/scrfd_10g.onnx",
        "https://huggingface.co/LPDoctor/insightface/resolve/main/scrfd_10g_bnkps.onnx",
        "Детектор лиц SCRFD (экспорт insightface)",
    ),
    _ModelFile(
        "realesrgan/RealESRGAN_x2plus.onnx",
        "https://huggingface.co/tidus2102/Real-ESRGAN/resolve/main/Real-ESRGAN_x2plus.onnx",
        "Real-ESRGAN x2plus",
    ),
    _ModelFile(
        "realesrgan/RealESRGAN_x4plus.onnx",
        "https://huggingface.co/qualcomm/Real-ESRGAN-x4plus/resolve/"
        "563b725f56492b0a966ed992ad21c450bb287f0e/Real-ESRGAN-x4plus.onnx",
        "Real-ESRGAN x4plus",
    ),
    _ModelFile(
        "gfpgan/GFPGAN_1.4.onnx",
        "https://huggingface.co/Neus/GFPGANv1.4/resolve/main/GFPGANv1.4.onnx",
        "GFPGAN v1.4",
    ),
    _ModelFile(
        "codeformer/codeformer.onnx",
        "https://huggingface.co/bluefoxcreation/Codeformer-ONNX/resolve/main/codeformer.onnx",
        "CodeFormer",
    ),
    _ModelFile(
        "ddcolor/ddcolor.onnx",
        "https://huggingface.co/facefusion/models-3.0.0/resolve/main/ddcolor.onnx",
        "DDColor (колоризация)",
    ),
)


def _head_request(url: str) -> urllib.request.Request:
    try:
        return urllib.request.Request(url, method="HEAD")
    except TypeError:
        req = urllib.request.Request(url)
        req.get_method = lambda: "HEAD"  # type: ignore[method-assign, assignment]
        return req


def _urlopen(req: urllib.request.Request, timeout: float = 300.0):
    """
    Обёртка над urllib.request.urlopen: только у неё есть аргумент context= для SSL.
    OpenerDirector.open() его не поддерживает (TypeError на части окружений).
    """
    ctx = ssl.create_default_context()
    try:
        return urllib.request.urlopen(req, context=ctx, timeout=timeout)
    except TypeError:
        return urllib.request.urlopen(req, timeout=timeout)


def estimate_total_bytes() -> int:
    """Грубая оценка размера (Content-Length суммируется по HEAD, при ошибке — 0)."""
    total = 0
    for item in _MANIFEST:
        try:
            req = _head_request(item.url)
            req.add_header("User-Agent", "HeritageRestore/10.0 (model check)")
            with _urlopen(req, timeout=60.0) as r:
                cl = r.headers.get("Content-Length")
                if cl and str(cl).isdigit():
                    total += int(cl)
        except (urllib.error.HTTPError, urllib.error.URLError, OSError, ValueError):
            continue
    return total


def _download_one(
    url: str,
    dest: Path,
    cancel_event: threading.Event,
    progress: Optional[Callable[[int, int], None]],
    chunk_size: int = 262_144,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    req = urllib.request.Request(url)
    req.add_header("User-Agent", "HeritageRestore/10.0")

    if tmp.exists():
        tmp.unlink()

    with _urlopen(req, timeout=300.0) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        read = 0
        with open(tmp, "wb") as f:
            while True:
                if cancel_event.is_set():
                    raise InterruptedError("Отменено пользователем")
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                read += len(chunk)
                if progress and total > 0:
                    progress(read, total)

    tmp.replace(dest)


def download_models_bundle(
    models_root: Optional[Path] = None,
    cancel_event: Optional[threading.Event] = None,
    overall_progress: Optional[Callable[[str, int, int, int, int], None]] = None,
) -> Tuple[bool, str]:
    """
    Скачивает полный набор моделей в ``models_root`` (по умолчанию рядом с exe).

    overall_progress: callback(phase_title, file_index, n_files, bytes_cur, bytes_total_file)
    """
    root = (models_root or get_models_install_root()) / "models"
    cancel_event = cancel_event or threading.Event()
    n = len(_MANIFEST)
    try:
        for i, item in enumerate(_MANIFEST):
            if cancel_event.is_set():
                return False, "Загрузка отменена."

            dest = root / item.rel_path

            def file_prog(cur: int, tot: int) -> None:
                if overall_progress:
                    overall_progress(item.title, i + 1, n, cur, tot)

            if overall_progress:
                overall_progress(f"Загрузка: {item.title}", i + 1, n, 0, 0)

            _download_one(item.url, dest, cancel_event, file_prog)

        return True, f"Модели установлены в:\n{root}"
    except InterruptedError as e:
        return False, str(e)
    except urllib.error.HTTPError as e:
        return False, f"Ошибка HTTP {e.code}: {e.reason}\n{e.geturl()}"
    except urllib.error.URLError as e:
        return False, f"Сеть: {e.reason}"
    except OSError as e:
        return False, f"Файл: {e}"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def manifest_titles() -> List[str]:
    return [m.title for m in _MANIFEST]
