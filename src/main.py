#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LebedevZai Heritage Restore v10.0
=================================
Профессиональное приложение для восстановления старых фотографий

Архитектура:
- Шаг 1: Автооценка снимка (OpenCV), точечная ретушь, препроцессинг и удаление дефектов
- Шаг 2: Гибридное восстановление лиц (GFPGAN + CodeFormer)
- Шаг 3: Нейросетевая колоризация (DDColor/DeOldify)
- Шаг 4: Super Resolution (Real-ESRGAN)
- Шаг 5: Финальная полировка

Авторы: LebedevZai Team
Лицензия: MIT
"""

import os
import sys
import cv2
import numpy as np
import onnxruntime as ort
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any, Callable

from photo_classification import classify_photo_color
from dataclasses import dataclass, field
from enum import Enum, auto
import threading
import queue
import json
import hashlib
import warnings
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
import traceback

warnings.filterwarnings('ignore')

# GUI imports
try:
    import customtkinter as ctk
    from PIL import Image, ImageTk, ImageDraw, ImageFilter, ImageEnhance
    from tkinter import filedialog, messagebox, ttk
    import tkinter as tk
except ImportError:
    print("Ошибка: Установите зависимости: pip install customtkinter Pillow")
    sys.exit(1)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('HeritageRestore')

try:
    from model_downloader import (
        download_models_bundle,
        estimate_total_bytes,
        get_models_install_root,
    )
except ImportError:
    download_models_bundle = None  # type: ignore[misc, assignment]
    estimate_total_bytes = None  # type: ignore[misc, assignment]
    get_models_install_root = None  # type: ignore[misc, assignment]


def _app_search_roots() -> List[Path]:
    """
    Каталоги для поиска config/ и models/: папка с .exe, затем PyInstaller (_MEIPASS),
    при разработке — корень репозитория.
    """
    roots: List[Path] = []
    if getattr(sys, "frozen", False):
        roots.append(Path(sys.executable).resolve().parent)
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            roots.append(Path(meipass))
    roots.append(Path(__file__).resolve().parent.parent)
    seen = set()
    ordered: List[Path] = []
    for r in roots:
        key = str(r.resolve())
        if key not in seen:
            seen.add(key)
            ordered.append(r.resolve())
    return ordered


# ============================================================================
# DATA CLASSES AND ENUMS
# ============================================================================

class ProcessingStep(Enum):
    """Этапы обработки изображения"""
    PREPROCESSING = auto()
    DEFECT_REMOVAL = auto()
    FACE_RESTORATION = auto()
    COLORIZATION = auto()
    SUPER_RESOLUTION = auto()
    POSTPROCESSING = auto()


class FaceRestorationMode(Enum):
    """Режимы восстановления лиц"""
    GFPGAN_ONLY = "gfpgan"
    CODEFORMER_ONLY = "codeformer"
    HYBRID_BALANCED = "hybrid_balanced"
    HYBRID_CODEFORMER_BIAS = "hybrid_codeformer"
    HYBRID_GFPGAN_BIAS = "hybrid_gfpgan"


class ColorizationMode(Enum):
    """Режимы колоризации"""
    DDCOLOR = "ddcolor"
    DEOLDIFY = "deoldify"
    AUTO = "auto"


@dataclass
class FaceInfo:
    """Информация о найденном лице"""
    bbox: Tuple[int, int, int, int]  # x, y, w, h
    landmarks: Optional[np.ndarray] = None
    confidence: float = 0.0
    size_category: str = "medium"  # small, medium, large
    quality_score: float = 0.0
    face_crop: Optional[np.ndarray] = None


@dataclass
class ProcessingConfig:
    """Конфигурация обработки"""
    # Face restoration
    face_restoration_mode: FaceRestorationMode = FaceRestorationMode.HYBRID_BALANCED
    face_restoration_strength: float = 0.7
    codeformer_fidelity: float = 0.9
    gfpgan_upscale: int = 2

    # Colorization
    colorization_mode: ColorizationMode = ColorizationMode.DDCOLOR
    colorization_strength: float = 0.8
    saturation_boost: float = 1.1

    # Super Resolution
    sr_enabled: bool = True
    sr_scale: int = 2
    sr_model: str = "RealESRGAN_x2plus"

    # Defect removal
    scratch_removal_strength: float = 0.0
    denoise_strength: float = 0.3
    # Рваные края, кракелюр, крупные «белые дыры», сильное зерно (как старые снимки)
    heavy_damage_restore: bool = False
    # Растр / halftone / сетка со скана книги или газеты (moiré)
    halftone_moire_reduce: bool = False
    # Архивный максимум: крупные тайлы SR, больше перекрытие, выше вход колоризации,
    # спектральное подавление сетки, агрессивнее NLM (больше RAM/времени, лучше чем «быстрые» онлайн-сжатия)
    archival_max_quality: bool = False
    # Автооценка (OpenCV) и точечная ретушь до основного конвейера
    auto_vision_touchup: bool = False

    # Post-processing
    sharpen_strength: float = 0.3
    contrast_enhance: float = 1.1

    # Performance
    use_gpu: bool = True
    max_workers: int = 4

    def apply_one_click_profile(
        self,
        use_gpu: bool = True,
        image: Optional[np.ndarray] = None,
    ) -> None:
        """
        Настройки «одна кнопка» для сильно повреждённых архивных снимков
        (зерно, полосы скана, пятна, детское лицо).
        """
        self.heavy_damage_restore = True
        self.halftone_moire_reduce = False
        self.archival_max_quality = True
        # Conservative defaults: avoid broad heuristic repainting on family archives.
        # Do not let an unvalidated heuristic repaint family-photo detail.
        # Enable scratch removal only after the dedicated learned detector is integrated.
        self.scratch_removal_strength = 0.0
        self.denoise_strength = 0.22
        self.face_restoration_mode = FaceRestorationMode.CODEFORMER_ONLY
        self.face_restoration_strength = 0.48
        self.codeformer_fidelity = 0.88
        self.auto_vision_touchup = False
        self.colorization_mode = ColorizationMode.DDCOLOR
        self.colorization_strength = 0.76
        self.saturation_boost = 1.06
        self.sr_enabled = True
        self.sharpen_strength = 0.2
        self.contrast_enhance = 1.14
        self.use_gpu = use_gpu
        if image is not None and len(image.shape) >= 2:
            mh, mw = int(image.shape[0]), int(image.shape[1])
            self.sr_scale = 4 if min(mh, mw) < 420 else 2
        else:
            self.sr_scale = 2


@dataclass
class AppState:
    """Состояние приложения"""
    original_image: Optional[np.ndarray] = None
    current_image: Optional[np.ndarray] = None
    processed_image: Optional[np.ndarray] = None
    faces: List[FaceInfo] = field(default_factory=list)
    processing_history: List[np.ndarray] = field(default_factory=list)
    history_index: int = -1
    is_processing: bool = False
    zoom_level: float = 1.0
    pan_offset: Tuple[int, int] = (0, 0)


# ============================================================================
# MODEL MANAGER - Управление ONNX моделями
# ============================================================================

class ModelManager:
    """
    Менеджер для загрузки и управления ONNX моделями.
    Поддерживает GPU (CUDA) и CPU inference.
    """

    _instance = None
    _models: Dict[str, ort.InferenceSession] = {}
    _model_providers: Dict[str, Tuple[str, ...]] = {}
    _model_paths: Dict[str, str] = {}

    # Пути к моделям по умолчанию
    DEFAULT_MODELS = {
        'gfpgan_1.4': 'models/gfpgan/GFPGAN_1.4.onnx',
        'codeformer': 'models/codeformer/codeformer.onnx',
        'ddcolor': 'models/ddcolor/ddcolor.onnx',
        'deoldify': 'models/deoldify/deoldify.onnx',
        'realesrgan_x2': 'models/realesrgan/RealESRGAN_x2plus.onnx',
        'realesrgan_x4': 'models/realesrgan/RealESRGAN_x4plus.onnx',
        'face_detector': 'models/detection/scrfd_10g.onnx',
        'landmarks': 'models/detection/2d106det.onnx',
    }

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if not self._models:
            self._init_paths()

    def _init_paths(self):
        """Инициализация путей к моделям"""
        search_roots = _app_search_roots()
        primary = search_roots[0]

        self._model_paths = self.DEFAULT_MODELS.copy()
        config_path: Optional[Path] = None
        for root in search_roots:
            candidate = root / 'config' / 'model_paths.json'
            if candidate.exists():
                config_path = candidate
                break

        if config_path is None:
            config_path = primary / 'config' / 'model_paths.json'

        if config_path.exists():
            with open(config_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            nested = data.get('models') if isinstance(data, dict) else None
            if isinstance(nested, dict):
                self._model_paths.update(
                    {k: v for k, v in nested.items() if isinstance(v, str)}
                )
            elif isinstance(data, dict):
                skip = {'models', 'model_urls', 'settings', 'gpu'}
                for k, v in data.items():
                    if k in skip or not isinstance(v, str):
                        continue
                    self._model_paths[k] = v

        # Абсолютные пути: сначала рядом с .exe, затем в bundle, иначе относительно primary
        for key, path in list(self._model_paths.items()):
            if not isinstance(path, str):
                del self._model_paths[key]
                continue
            p = Path(path)
            if p.is_absolute():
                self._model_paths[key] = str(p)
                continue
            resolved: Optional[Path] = None
            for root in search_roots:
                cand = (root / path).resolve()
                if cand.is_file():
                    resolved = cand
                    break
            self._model_paths[key] = str(
                resolved if resolved is not None else (primary / path).resolve()
            )

    def get_providers(self, use_gpu: bool = True) -> List[str]:
        """Получить список провайдеров для inference"""
        available = ort.get_available_providers()

        if use_gpu:
            if 'CUDAExecutionProvider' in available:
                return ['CUDAExecutionProvider', 'CPUExecutionProvider']
            elif 'DmlExecutionProvider' in available:  # DirectML для Windows
                return ['DmlExecutionProvider', 'CPUExecutionProvider']

        return ['CPUExecutionProvider']

    def load_model(self, model_name: str, use_gpu: bool = True) -> Optional[ort.InferenceSession]:
        """Загрузить модель по имени"""
        providers = self.get_providers(use_gpu)
        cached_providers = self._model_providers.get(model_name)
        if model_name in self._models and cached_providers == tuple(providers):
            return self._models[model_name]
        if model_name in self._models:
            # Recreate the session if the user switched CPU/GPU providers.
            self._models.pop(model_name, None)
            self._model_providers.pop(model_name, None)

        model_path = self._model_paths.get(model_name)
        if not model_path:
            logger.warning(f"Путь к модели {model_name} не найден")
            return None

        if not Path(model_path).exists():
            logger.warning(f"Файл модели не найден: {model_path}")
            return None

        try:
            session = ort.InferenceSession(
                model_path,
                providers=providers,
                sess_options=self._get_session_options()
            )
            self._models[model_name] = session
            self._model_providers[model_name] = tuple(providers)
            logger.info(f"Модель {model_name} загружена успешно ({providers[0]})")
            return session
        except Exception as e:
            logger.error(f"Ошибка загрузки модели {model_name}: {e}")
            return None

    def _get_session_options(self) -> ort.SessionOptions:
        """Настройки сессии ONNX Runtime"""
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        _thr = os.environ.get("HERITAGE_ORT_THREADS", "").strip()
        if _thr.isdigit():
            n = max(1, int(_thr))
        else:
            n = max(1, os.cpu_count() or 8)
        n = min(n, 32)
        options.intra_op_num_threads = n
        # A high inter-op count rarely helps these single-image ONNX graphs and
        # can oversubscribe older CPUs; keep graph-level parallelism conservative.
        options.inter_op_num_threads = 1
        return options

    def unload_model(self, model_name: str):
        """Выгрузить модель из памяти"""
        if model_name in self._models:
            del self._models[model_name]
            self._model_providers.pop(model_name, None)
            logger.info(f"Модель {model_name} выгружена")

    def unload_all(self):
        """Выгрузить все модели"""
        self._models.clear()
        self._model_providers.clear()
        logger.info("Все модели выгружены")

    def reload_paths(self) -> None:
        """Перечитать пути после скачивания файлов на диск (сессии сбрасываются)."""
        self.unload_all()
        self._init_paths()

    def is_model_loaded(self, model_name: str) -> bool:
        """Проверить, загружена ли модель"""
        return model_name in self._models


# ============================================================================
# IMAGE PROCESSING UTILITIES
# ============================================================================

class ImageUtils:
    """Утилиты для обработки изображений"""

    @staticmethod
    def load_image(path: str) -> Optional[np.ndarray]:
        """Загрузить изображение из файла"""
        try:
            # Пробуем через OpenCV
            img = cv2.imread(path)
            if img is not None:
                return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Пробуем через PIL для форматов с альфа-каналом
            pil_img = Image.open(path).convert('RGB')
            return np.array(pil_img)
        except Exception as e:
            logger.error(f"Ошибка загрузки изображения: {e}")
            return None

    @staticmethod
    def save_image(image: np.ndarray, path: str, quality: int = 95) -> bool:
        """Сохранить изображение"""
        try:
            ext = Path(path).suffix.lower()
            pil_img = Image.fromarray(image)

            if ext in ['.jpg', '.jpeg']:
                pil_img.save(path, 'JPEG', quality=quality, subsampling=0)
            elif ext == '.png':
                pil_img.save(path, 'PNG', compress_level=6)
            elif ext == '.tiff':
                pil_img.save(path, 'TIFF', compression='lzw')
            else:
                pil_img.save(path, quality=quality)

            logger.info(f"Изображение сохранено: {path}")
            return True
        except Exception as e:
            logger.error(f"Ошибка сохранения: {e}")
            return False

    @staticmethod
    def resize_for_processing(
        image: np.ndarray,
        max_size: int = 2048,
        min_size: int = 512
    ) -> Tuple[np.ndarray, float]:
        """
        Изменить размер для оптимальной обработки.
        Возвращает изменённое изображение и коэффициент масштабирования.
        """
        h, w = image.shape[:2]
        max_dim = max(h, w)
        min_dim = min(h, w)

        scale = 1.0

        if max_dim > max_size:
            scale = max_size / max_dim
        elif min_dim < min_size:
            scale = min_size / min_dim

        if scale != 1.0:
            new_w = int(w * scale)
            new_h = int(h * scale)
            resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
            return resized, scale

        return image, scale

    @staticmethod
    def normalize_image(image: np.ndarray, dtype: str = 'float32') -> np.ndarray:
        """Нормализация изображения для модели"""
        img = image.astype(np.float32)
        img = img / 255.0
        img = (img - 0.5) / 0.5  # Нормализация к [-1, 1]

        if dtype == 'float16':
            img = img.astype(np.float16)

        return img

    @staticmethod
    def denormalize_image(image: np.ndarray) -> np.ndarray:
        """Денормализация изображения после модели"""
        img = image * 0.5 + 0.5
        img = np.clip(img * 255, 0, 255).astype(np.uint8)
        return img

    @staticmethod
    def create_tile_grid(
        image: np.ndarray,
        tile_size: int = 512,
        overlap: int = 32
    ) -> List[Tuple[int, int, np.ndarray]]:
        """
        Разбить изображение на тайлы для обработки больших изображений.
        Возвращает список (x, y, tile).
        """
        h, w = image.shape[:2]
        tiles = []
        stride = tile_size - overlap

        for y in range(0, h, stride):
            for x in range(0, w, stride):
                # Вычисляем границы тайла
                x1 = max(0, x)
                y1 = max(0, y)
                x2 = min(w, x + tile_size)
                y2 = min(h, y + tile_size)

                tile = image[y1:y2, x1:x2]

                # Паддинг если нужно
                if tile.shape[0] < tile_size or tile.shape[1] < tile_size:
                    padded = np.zeros((tile_size, tile_size, 3), dtype=image.dtype)
                    padded[:tile.shape[0], :tile.shape[1]] = tile
                    tile = padded

                tiles.append((x1, y1, tile))

        return tiles

    @staticmethod
    def merge_tiles(
        tiles: List[Tuple[int, int, np.ndarray]],
        original_size: Tuple[int, int],
        tile_size: int = 512,
        overlap: int = 32
    ) -> np.ndarray:
        """Собрать изображение из тайлов с учётом перекрытия"""
        h, w = original_size
        result = np.zeros((h, w, 3), dtype=np.float32)
        weight = np.zeros((h, w), dtype=np.float32)

        # Создаём весовое окно для плавного слияния
        window = np.ones((tile_size, tile_size), dtype=np.float32)
        fade_size = overlap // 2

        # Плавные переходы по краям
        for i in range(fade_size):
            alpha = i / fade_size
            window[i, :] *= alpha
            window[-i-1, :] *= alpha
            window[:, i] *= alpha
            window[:, -i-1] *= alpha

        for x, y, tile in tiles:
            tile_h, tile_w = tile.shape[:2]

            # Обрезаем до реального размера
            actual_window = window[:tile_h, :tile_w]

            y_slice = slice(y, min(y + tile_h, h))
            x_slice = slice(x, min(x + tile_w, w))

            actual_h = y_slice.stop - y_slice.start
            actual_w = x_slice.stop - x_slice.start

            result[y_slice, x_slice] += tile[:actual_h, :actual_w] * actual_window[:actual_h, :actual_w, np.newaxis]
            weight[y_slice, x_slice] += actual_window[:actual_h, :actual_w]

        # Нормализация
        weight = np.maximum(weight, 1e-8)
        result = result / weight[:, :, np.newaxis]
        result = np.clip(result, 0, 255).astype(np.uint8)

        return result


# ============================================================================
# FACE DETECTOR - Детекция лиц
# ============================================================================

class FaceDetector:
    """
    Детектор лиц с использованием SCRFD (опционально RetinaFace).
    Поддерживает мульти-масштабную детекцию.
    """

    def __init__(self, model_manager: ModelManager, use_gpu: bool = True):
        self.model_manager = model_manager
        self.use_gpu = use_gpu
        self.session = None
        self.input_size = (640, 640)

    def load_model(self) -> bool:
        """Загрузить модель детекции"""
        self.session = self.model_manager.load_model('face_detector', self.use_gpu)
        return self.session is not None

    def detect(self, image: np.ndarray, conf_threshold: float = 0.5) -> List[FaceInfo]:
        """
        Детектировать лица на изображении.

        Args:
            image: Входное изображение RGB
            conf_threshold: Порог уверенности

        Returns:
            Список объектов FaceInfo
        """
        if self.session is None:
            if not self.load_model():
                logger.warning("Модель детекции не загружена, использую OpenCV")
                return self._detect_opencv(image, conf_threshold)

        # Подготовка изображения
        h, w = image.shape[:2]
        input_img = self._preprocess(image)

        # Inference
        input_name = self.session.get_inputs()[0].name
        outputs = self.session.run(None, {input_name: input_img})

        # Парсинг результатов
        faces = self._parse_outputs(outputs, (h, w), conf_threshold)

        return faces

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        """Предобработка для модели"""
        h, w = image.shape[:2]
        scale = min(self.input_size[0] / h, self.input_size[1] / w)
        new_h, new_w = int(h * scale), int(w * scale)

        resized = cv2.resize(image, (new_w, new_h))

        # Паддинг
        pad_h = self.input_size[0] - new_h
        pad_w = self.input_size[1] - new_w
        padded = np.pad(resized, ((0, pad_h), (0, pad_w), (0, 0)), mode='constant')

        # Нормализация
        normalized = (padded.astype(np.float32) - 127.5) / 128.0
        return np.transpose(normalized, (2, 0, 1))[np.newaxis, ...]

    def _parse_outputs(
        self,
        outputs: List[np.ndarray],
        original_size: Tuple[int, int],
        conf_threshold: float
    ) -> List[FaceInfo]:
        """Парсинг выходов модели"""
        faces = []
        h, w = original_size

        # SCRFD формат выхода
        for output in outputs:
            if output.shape[-1] >= 5:  # x, y, w, h, conf
                detections = output.reshape(-1, output.shape[-1])

                for det in detections:
                    conf = det[4] if len(det) > 4 else det[-1]
                    if conf < conf_threshold:
                        continue

                    x1, y1 = int(det[0] * w / self.input_size[1]), int(det[1] * h / self.input_size[0])
                    x2, y2 = int(det[2] * w / self.input_size[1]), int(det[3] * h / self.input_size[0])

                    # Валидация координат
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)

                    if x2 <= x1 or y2 <= y1:
                        continue

                    face_w = x2 - x1
                    face_h = y2 - y1

                    # Определение размера лица
                    face_diag = np.sqrt(face_w**2 + face_h**2)
                    if face_diag < 50:
                        size_cat = "small"
                    elif face_diag < 150:
                        size_cat = "medium"
                    else:
                        size_cat = "large"

                    face = FaceInfo(
                        bbox=(x1, y1, face_w, face_h),
                        confidence=float(conf),
                        size_category=size_cat
                    )
                    faces.append(face)

        # NMS
        faces = self._nms(faces, 0.4)
        return faces

    def _nms(self, faces: List[FaceInfo], iou_threshold: float) -> List[FaceInfo]:
        """Non-Maximum Suppression"""
        if len(faces) <= 1:
            return faces

        # Сортировка по уверенности
        faces = sorted(faces, key=lambda f: f.confidence, reverse=True)
        keep = []

        while faces:
            current = faces.pop(0)
            keep.append(current)

            remaining = []
            for face in faces:
                iou = self._calculate_iou(current.bbox, face.bbox)
                if iou < iou_threshold:
                    remaining.append(face)
            faces = remaining

        return keep

    @staticmethod
    def _calculate_iou(box1: Tuple, box2: Tuple) -> float:
        """Вычислить IoU двух bbox"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[0] + box1[2], box2[0] + box2[2])
        y2 = min(box1[1] + box1[3], box2[1] + box2[3])

        if x2 <= x1 or y2 <= y1:
            return 0.0

        inter = (x2 - x1) * (y2 - y1)
        union = box1[2] * box1[3] + box2[2] * box2[3] - inter

        return inter / max(union, 1e-8)

    def _detect_opencv(self, image: np.ndarray, conf_threshold: float) -> List[FaceInfo]:
        """Fallback детекция через OpenCV DNN"""
        h, w = image.shape[:2]

        # Используем встроенный детектор OpenCV
        net = cv2.dnn.readNetFromCaffe(
            cv2.data.haarcascades.replace('haarcascades', 'dnn') + 'deploy.prototxt',
            cv2.data.haarcascades.replace('haarcascades', 'dnn') + 'res10_300x300_ssd_iter_140000.caffemodel'
        )

        blob = cv2.dnn.blobFromImage(image, 1.0, (300, 300), (104, 177, 123))
        net.setInput(blob)
        detections = net.forward()

        faces = []
        for i in range(detections.shape[2]):
            conf = detections[0, 0, i, 2]
            if conf < conf_threshold:
                continue

            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype(int)

            face = FaceInfo(
                bbox=(x1, y1, x2 - x1, y2 - y1),
                confidence=float(conf)
            )
            faces.append(face)

        return faces


# ============================================================================
# FACE RESTORER - Гибридное восстановление лиц
# ============================================================================

class FaceRestorer:
    """
    Гибридное восстановление лиц с использованием GFPGAN и CodeFormer.

    Режимы:
    - GFPGAN_ONLY: Только GFPGAN (лучше для текстуры кожи)
    - CODEFORMER_ONLY: Только CodeFormer (лучше для структуры лица)
    - HYBRID_BALANCED: Сбалансированный гибрид
    - HYBRID_CODEFORMER_BIAS: Гибрид с уклоном на CodeFormer
    - HYBRID_GFPGAN_BIAS: Гибрид с уклоном на GFPGAN
    """

    def __init__(self, model_manager: ModelManager, use_gpu: bool = True):
        self.model_manager = model_manager
        self.use_gpu = use_gpu
        self.gfpgan_session = None
        self.codeformer_session = None

    def load_models(self) -> bool:
        """Загрузить все модели восстановления"""
        self.gfpgan_session = self.model_manager.load_model('gfpgan_1.4', self.use_gpu)
        self.codeformer_session = self.model_manager.load_model('codeformer', self.use_gpu)

        return self.gfpgan_session is not None or self.codeformer_session is not None

    def restore_face(
        self,
        face_image: np.ndarray,
        mode: FaceRestorationMode,
        strength: float = 0.7,
        codeformer_fidelity: float = 0.9
    ) -> np.ndarray:
        """
        Восстановить лицо с использованием выбранного режима.

        Args:
            face_image: Кадрированное изображение лица
            mode: Режим восстановления
            strength: Общая сила восстановления (0-1)
            codeformer_fidelity: Fidelity для CodeFormer (0-1)

        Returns:
            Восстановленное изображение лица
        """
        if mode == FaceRestorationMode.GFPGAN_ONLY:
            return self._restore_gfpgan(face_image, strength)
        elif mode == FaceRestorationMode.CODEFORMER_ONLY:
            return self._restore_codeformer(face_image, strength, codeformer_fidelity)
        else:
            return self._restore_hybrid(face_image, mode, strength, codeformer_fidelity)

    def _restore_gfpgan(self, face: np.ndarray, strength: float) -> np.ndarray:
        """Восстановление GFPGAN"""
        if self.gfpgan_session is None:
            logger.warning("GFPGAN не загружен, возвращаю оригинал")
            return face

        try:
            # Подготовка
            input_tensor = self._prepare_face_input(face)

            # Inference
            input_name = self.gfpgan_session.get_inputs()[0].name
            output = self.gfpgan_session.run(None, {input_name: input_tensor})[0]

            # Постобработка
            restored = self._process_face_output(output, face.shape)

            # Blending
            return self._blend_images(face, restored, strength)

        except Exception as e:
            logger.error(f"Ошибка GFPGAN: {e}")
            return face

    def _restore_codeformer(
        self,
        face: np.ndarray,
        strength: float,
        fidelity: float
    ) -> np.ndarray:
        """Восстановление CodeFormer"""
        if self.codeformer_session is None:
            logger.warning("CodeFormer не загружен, возвращаю оригинал")
            return face

        try:
            # Подготовка
            input_tensor = self._prepare_face_input(face)

            # Inference
            input_name = self.codeformer_session.get_inputs()[0].name
            output = self.codeformer_session.run(None, {input_name: input_tensor})[0]

            # Постобработка
            restored = self._process_face_output(output, face.shape)

            # CodeFormer fidelity blending
            # fidelity = 1 означает максимальное сохранение оригинала
            blend_weight = strength * (1 - fidelity)
            return self._blend_images(face, restored, blend_weight)

        except Exception as e:
            logger.error(f"Ошибка CodeFormer: {e}")
            return face

    def _restore_hybrid(
        self,
        face: np.ndarray,
        mode: FaceRestorationMode,
        strength: float,
        codeformer_fidelity: float
    ) -> np.ndarray:
        """
        Гибридное восстановление: сначала CodeFormer для структуры,
        затем GFPGAN для текстуры.
        """
        # Определяем веса для гибридного подхода
        weights = {
            FaceRestorationMode.HYBRID_BALANCED: (0.5, 0.5),
            FaceRestorationMode.HYBRID_CODEFORMER_BIAS: (0.7, 0.3),
            FaceRestorationMode.HYBRID_GFPGAN_BIAS: (0.3, 0.7),
        }
        codeformer_weight, gfpgan_weight = weights.get(mode, (0.5, 0.5))

        results = []

        # CodeFormer для структуры
        if self.codeformer_session is not None:
            codeformer_result = self._restore_codeformer(face, strength, codeformer_fidelity)
            results.append((codeformer_result, codeformer_weight))

        # GFPGAN для текстуры
        if self.gfpgan_session is not None:
            gfpgan_result = self._restore_gfpgan(face, strength)
            results.append((gfpgan_result, gfpgan_weight))

        if not results:
            return face

        # Комбинируем результаты
        if len(results) == 1:
            return results[0][0]

        # Взвешенное смешивание
        total_weight = sum(w for _, w in results)
        blended = np.zeros_like(face, dtype=np.float32)

        for result, weight in results:
            blended += result.astype(np.float32) * (weight / total_weight)

        blended = np.clip(blended, 0, 255).astype(np.uint8)

        # Финальный blend с оригиналом
        return self._blend_images(face, blended, strength)

    def _prepare_face_input(self, face: np.ndarray, target_size: int = 512) -> np.ndarray:
        """Подготовка лица для модели"""
        # Resize до целевого размера
        h, w = face.shape[:2]
        scale = target_size / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)

        resized = cv2.resize(face, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Паддинг до квадратного
        pad_h = (target_size - new_h) // 2
        pad_w = (target_size - new_w) // 2

        padded = np.pad(
            resized,
            ((pad_h, target_size - new_h - pad_h), (pad_w, target_size - new_w - pad_w), (0, 0)),
            mode='constant',
            constant_values=0
        )

        # Нормализация [-1, 1]
        normalized = (padded.astype(np.float32) / 255.0 - 0.5) / 0.5
        return np.transpose(normalized, (2, 0, 1))[np.newaxis, ...]

    def _process_face_output(self, output: np.ndarray, original_shape: Tuple) -> np.ndarray:
        """Обработка выхода модели"""
        # Выход: [B, C, H, W] -> [H, W, C]
        output = np.transpose(output[0], (1, 2, 0))
        output = (output * 0.5 + 0.5) * 255
        output = np.clip(output, 0, 255).astype(np.uint8)

        # Remove the padding added by _prepare_face_input before restoring the
        # original aspect ratio. Resizing the entire padded square stretched
        # non-square faces and introduced black-edge contamination.
        h, w = original_shape[:2]
        out_h, out_w = output.shape[:2]
        scale = min(out_h / float(max(1, h)), out_w / float(max(1, w)))
        new_h = max(1, min(out_h, int(h * scale)))
        new_w = max(1, min(out_w, int(w * scale)))
        pad_top = max(0, (out_h - new_h) // 2)
        pad_left = max(0, (out_w - new_w) // 2)
        content = output[pad_top:pad_top + new_h, pad_left:pad_left + new_w]
        if content.size == 0:
            return cv2.resize(output, (w, h), interpolation=cv2.INTER_CUBIC)
        return cv2.resize(content, (w, h), interpolation=cv2.INTER_CUBIC)

    @staticmethod
    def _blend_images(
        original: np.ndarray,
        restored: np.ndarray,
        strength: float
    ) -> np.ndarray:
        """Смешивание оригинала и восстановленного изображения"""
        if strength >= 1.0:
            return restored
        if strength <= 0.0:
            return original

        # Проверка размеров
        if original.shape != restored.shape:
            restored = cv2.resize(restored, (original.shape[1], original.shape[0]))

        return cv2.addWeighted(
            original, 1 - strength,
            restored, strength,
            0
        )


# ============================================================================
# COLORIZER - Нейросетевая колоризация
# ============================================================================

class Colorizer:
    """
    Колоризация чёрно-белых изображений с использованием DDColor или DeOldify.
    """

    def __init__(self, model_manager: ModelManager, use_gpu: bool = True):
        self.model_manager = model_manager
        self.use_gpu = use_gpu
        self.session = None
        self.current_mode = None

    def load_model(self, mode: ColorizationMode = ColorizationMode.DDCOLOR) -> bool:
        """Загрузить модель колоризации"""
        model_name = 'ddcolor' if mode == ColorizationMode.DDCOLOR else 'deoldify'
        self.session = self.model_manager.load_model(model_name, self.use_gpu)

        if self.session is not None:
            self.current_mode = mode
            return True
        return False

    def colorize(
        self,
        image: np.ndarray,
        strength: float = 0.8,
        saturation_boost: float = 1.1,
    ) -> np.ndarray:
        """
        Колоризация изображения.

        Args:
            image: Входное изображение RGB
            strength: Сила колоризации (0-1)
            saturation_boost: Коэффициент насыщенности

        Returns:
            Колоризированное изображение
        """
        if self.session is None:
            logger.warning("Модель колоризации не загружена")
            return image

        try:
            # Проверяем, является ли изображение уже цветным
            if not self._is_grayscale(image):
                # Если уже цветное, можно пропустить или усилить цвета
                return self._enhance_colors(image, saturation_boost)

            # Подготовка для модели (ONNX DDColor обычно фиксирован на 512)
            input_tensor = self._prepare_input(image)

            # Inference
            input_name = self.session.get_inputs()[0].name
            output = self.session.run(None, {input_name: input_tensor})[0]

            # Постобработка
            colorized = self._process_output(output, image)

            # Регулировка насыщенности
            colorized = self._adjust_saturation(colorized, saturation_boost)

            # Blending с оригиналом
            return self._blend_with_original(image, colorized, strength)

        except Exception as e:
            logger.error(f"Ошибка колоризации: {e}")
            return image

    def _is_grayscale(self, image: np.ndarray, threshold: float = 0.1) -> bool:
        """Проверить, является ли изображение чёрно-белым"""
        if len(image.shape) == 2:
            return True

        # A uniform sepia cast can create a large RGB channel difference even
        # when the photograph contains no real colour information.
        return classify_photo_color(image) in ("grayscale", "sepia")

    def _prepare_input(self, image: np.ndarray, target_size: int = 512) -> np.ndarray:
        """Подготовка входа для модели"""
        # Конвертируем в LAB для L канала
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            l_channel = lab[:, :, 0]
        else:
            l_channel = image

        # Resize
        h, w = l_channel.shape
        scale = target_size / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)

        resized = cv2.resize(l_channel, (new_w, new_h))

        # Паддинг
        pad_h = target_size - new_h
        pad_w = target_size - new_w

        padded = np.pad(
            resized,
            ((0, pad_h), (0, pad_w)),
            mode='constant',
            constant_values=0
        )

        # Нормализация
        normalized = (padded.astype(np.float32) / 255.0 - 0.5) / 0.5
        return normalized[np.newaxis, np.newaxis, ...]

    def _process_output(self, output: np.ndarray, original: np.ndarray) -> np.ndarray:
        """Обработка выхода модели: ab от сети + L из исходного снимка (OpenCV LAB)."""
        ab = np.transpose(output[0], (1, 2, 0))
        ab = (ab * 0.5 + 0.5) * 255 - 128

        h, w = original.shape[:2]
        ab = cv2.resize(ab, (w, h))
        ab_cv = np.clip(ab.astype(np.float32) + 128.0, 0, 255)

        if len(original.shape) == 3:
            src = original
        else:
            src = cv2.cvtColor(original, cv2.COLOR_GRAY2RGB)
        l = cv2.cvtColor(src, cv2.COLOR_RGB2LAB)[:, :, 0].astype(np.float32)

        lab = np.zeros((h, w, 3), dtype=np.float32)
        lab[:, :, 0] = l
        lab[:, :, 1:] = ab_cv

        return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)

    def _adjust_saturation(self, image: np.ndarray, factor: float) -> np.ndarray:
        """Регулировка насыщенности"""
        if factor == 1.0:
            return image

        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * factor, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    def _enhance_colors(self, image: np.ndarray, saturation_boost: float) -> np.ndarray:
        """Улучшение цветов для уже цветных изображений"""
        return self._adjust_saturation(image, saturation_boost)

    def _blend_with_original(
        self,
        original: np.ndarray,
        colorized: np.ndarray,
        strength: float
    ) -> np.ndarray:
        """Смешивание с оригиналом"""
        # Preserve the archival warm cast when the source is sepia; use a
        # neutral luminance base only for genuinely monochrome photographs.
        if classify_photo_color(original) == "sepia":
            base = original
        else:
            gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
            base = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

        return cv2.addWeighted(
            base, 1 - strength,
            colorized, strength,
            0
        )


# ============================================================================
# SUPER RESOLUTION - Real-ESRGAN
# ============================================================================

class SuperResolution:
    """
    Повышение разрешения с использованием Real-ESRGAN.
    """

    def __init__(self, model_manager: ModelManager, use_gpu: bool = True):
        self.model_manager = model_manager
        self.use_gpu = use_gpu
        self.session = None
        self.scale = 2

    def load_model(self, scale: int = 2) -> bool:
        """Загрузить модель SR"""
        model_name = f'realesrgan_x{scale}'
        self.session = self.model_manager.load_model(model_name, self.use_gpu)

        if self.session is not None:
            self.scale = scale
            return True

        # Fallback на x2
        if scale != 2:
            return self.load_model(2)
        return False

    def upscale(
        self,
        image: np.ndarray,
        scale: Optional[int] = None,
        tile_size: int = 512,
        overlap: int = 32,
    ) -> np.ndarray:
        """
        Повысить разрешение изображения.

        Args:
            image: Входное изображение
            scale: Масштаб (2 или 4)
            tile_size: Размер тайла для обработки больших изображений
            overlap: Перекрытие тайлов (больше — меньше швов, тяжелее по памяти)

        Returns:
            Изображение с повышенным разрешением
        """
        if self.session is None:
            if not self.load_model(scale or 2):
                logger.warning("Модель SR не загружена, использую интерполяцию")
                return self._fallback_upscale(image, scale or 2)

        target_scale = scale or self.scale
        h, w = image.shape[:2]

        # Для больших изображений используем тайловую обработку
        if max(h, w) > tile_size:
            return self._upscale_tiled(image, target_scale, tile_size, overlap)
        else:
            return self._upscale_single(image, target_scale)

    def _upscale_single(self, image: np.ndarray, scale: int) -> np.ndarray:
        """Upscale одного изображения целиком"""
        try:
            input_tensor = self._prepare_input(image)

            input_name = self.session.get_inputs()[0].name
            output = self.session.run(None, {input_name: input_tensor})[0]

            return self._process_output(output)

        except Exception as e:
            logger.error(f"Ошибка SR: {e}")
            return self._fallback_upscale(image, scale)

    def _upscale_tiled(
        self,
        image: np.ndarray,
        scale: int,
        tile_size: int,
        overlap: int = 32,
    ) -> np.ndarray:
        """Тайловый upscale для больших изображений"""
        h, w = image.shape[:2]
        overlap = max(8, min(overlap, tile_size // 2 - 1))

        # Разбиваем на тайлы
        tiles = ImageUtils.create_tile_grid(image, tile_size, overlap)

        # Обрабатываем каждый тайл
        processed_tiles = []
        for x, y, tile in tiles:
            upscaled_tile = self._upscale_single(tile, scale)
            processed_tiles.append((x * scale, y * scale, upscaled_tile))

        # Собираем обратно
        new_h, new_w = h * scale, w * scale
        result = ImageUtils.merge_tiles(
            processed_tiles,
            (new_h, new_w),
            tile_size * scale,
            overlap * scale
        )

        return result

    def _prepare_input(self, image: np.ndarray) -> np.ndarray:
        """Подготовка входа"""
        normalized = image.astype(np.float32) / 255.0
        return np.transpose(normalized, (2, 0, 1))[np.newaxis, ...]

    def _process_output(self, output: np.ndarray) -> np.ndarray:
        """Обработка выхода"""
        output = np.transpose(output[0], (1, 2, 0))
        output = np.clip(output * 255, 0, 255).astype(np.uint8)
        return output

    def _fallback_upscale(self, image: np.ndarray, scale: int) -> np.ndarray:
        """Fallback через Lanczos интерполяцию"""
        h, w = image.shape[:2]
        return cv2.resize(
            image,
            (w * scale, h * scale),
            interpolation=cv2.INTER_LANCZOS4
        )


# ============================================================================
# DEFECT REMOVER - Удаление дефектов
# ============================================================================

class DefectRemover:
    """
    Удаление дефектов: царапин, трещин, пыли, пятен.
    Включает автоматический и ручной режимы.
    """

    def __init__(self):
        self.scratch_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    def fill_emulsion_loss(
        self,
        image: np.ndarray,
        strength: float = 0.65
    ) -> np.ndarray:
        """
        Заполнение крупных потерь эмульсии / «белых дыр» и всплесков по краям кадра.
        Полезно для сильно повреждённых отпечатков до остального пайплайна.
        """
        if strength <= 0:
            return image

        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        h, w = gray.shape
        p97 = float(np.percentile(gray, 97))
        p50 = float(np.percentile(gray, 50))
        hi = min(252.0, max(225.0, p97 + 6.0))
        if p97 - p50 < 28.0:
            hi = min(250.0, p97 + 4.0)

        mask = (gray >= hi).astype(np.uint8) * 255
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        filtered = np.zeros_like(mask)
        min_area = max(120, (h * w) // 40000)
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            rw = int(stats[i, cv2.CC_STAT_WIDTH])
            rh = int(stats[i, cv2.CC_STAT_HEIGHT])
            touches_edge = x <= 1 or y <= 1 or x + rw >= w - 2 or y + rh >= h - 2
            comp_mean = float(gray[labels == i].mean()) if area > 0 else 0.0
            if touches_edge or area > (h * w) * 0.004 or comp_mean >= hi - 3.0:
                filtered[labels == i] = 255

        if int(filtered.sum()) < 255 * 200:
            return image

        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        filtered = cv2.morphologyEx(filtered, cv2.MORPH_CLOSE, k)
        filtered = cv2.dilate(filtered, k, iterations=1)

        px = int(filtered.sum() // 255)
        rad = int(min(42, max(10, np.sqrt(px) / 3.5)))
        filled = cv2.inpaint(image, filtered, rad, cv2.INPAINT_NS)
        edge = cv2.Canny(filtered, 40, 120)
        if int(edge.sum()) > 0:
            filled = cv2.inpaint(filled, edge, max(3, rad // 3), cv2.INPAINT_TELEA)

        mix = float(min(0.92, max(0.35, strength)))
        return cv2.addWeighted(image, 1.0 - mix, filled, mix, 0)

    def reduce_halftone_screen(
        self,
        image: np.ndarray,
        strength: float = 0.45
    ) -> np.ndarray:
        """
        Ослабление растровой «газетной» сетки и moiré (скан с halftone).
        Пирамида вниз/вверх разрушает часть периодического узора; сила 0..~0.62.
        """
        if strength <= 0.02:
            return image
        h, w = image.shape[:2]
        if min(h, w) < 48:
            return image
        sh, sw = max(1, h // 2), max(1, w // 2)
        down = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA)
        up = cv2.resize(down, (w, h), interpolation=cv2.INTER_CUBIC)
        mix = min(0.62, float(strength))
        blended = cv2.addWeighted(image, 1.0 - mix, up, mix, 0)
        if strength >= 0.38 and min(h, w) >= 128:
            sh2, sw2 = max(1, int(h * 0.72)), max(1, int(w * 0.72))
            mid = cv2.resize(image, (sw2, sh2), interpolation=cv2.INTER_AREA)
            up2 = cv2.resize(mid, (w, h), interpolation=cv2.INTER_LANCZOS4)
            mix2 = min(0.28, (strength - 0.35) * 0.55)
            blended = cv2.addWeighted(blended, 1.0 - mix2, up2, mix2, 0)
        return blended

    def reduce_moire_spectral(
        self,
        image: np.ndarray,
        strength: float = 0.5
    ) -> np.ndarray:
        """
        Подавление периодической сетки в спектре яркости (гаussian-огибающая по log-амплитуде).
        Тяжелее по CPU/RAM, даёт заметный выигрыш на halftone при archival_max_quality.
        """
        if strength <= 0.02:
            return image
        h, w = image.shape[:2]
        if min(h, w) < 160:
            return image
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        L = lab[:, :, 0].astype(np.float32)
        dft = np.fft.fft2(L)
        dfts = np.fft.fftshift(dft)
        mag = np.abs(dfts).astype(np.float64)
        phase = np.angle(dfts)
        log_mag = np.log(mag + 1e-3)
        sigma = 2.2 + 4.5 * float(strength)
        smooth = cv2.GaussianBlur(log_mag.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)
        diff = (log_mag - smooth.astype(np.float64)).astype(np.float32)
        thr = float(np.percentile(diff, 99.15)) * (0.35 + 0.45 * float(strength))
        mask = diff > max(thr, 0.12)
        damp = 0.28 + 0.52 * float(strength)
        new_log = np.where(mask, log_mag * (1.0 - damp) + smooth.astype(np.float64) * damp, log_mag)
        new_mag = np.exp(np.clip(new_log, -12, 16)).astype(np.float64) - 1e-3
        new_mag = np.maximum(new_mag, 1e-6)
        scale = float(np.mean(mag)) / float(np.mean(new_mag) + 1e-6)
        new_mag *= scale
        new_dft = new_mag * np.exp(1j * phase)
        L2 = np.real(np.fft.ifft2(np.fft.ifftshift(new_dft))).astype(np.float32)
        L2 = np.clip(L2, 0, 255)
        out = lab.copy()
        out[:, :, 0] = L2.astype(np.uint8)
        rgb = cv2.cvtColor(out, cv2.COLOR_LAB2RGB)
        mix = min(0.82, 0.38 + 0.38 * float(strength))
        return cv2.addWeighted(image, 1.0 - mix, rgb, mix, 0)

    def reduce_vertical_scan_bands(
        self,
        image: np.ndarray,
        strength: float = 0.35
    ) -> np.ndarray:
        """
        Подавление вертикальных полос (FPN скана, борозды бумаги) через
        выравнивание средней яркости по столбцам.
        """
        if strength <= 0.03:
            return image
        mix = min(0.72, float(strength))
        g = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        col = cv2.reduce(g, 0, cv2.REDUCE_AVG).flatten().astype(np.float32)
        col -= float(np.mean(col))
        delta = (col * mix).reshape(1, -1, 1)
        corrected = np.clip(image.astype(np.float32) - delta, 0, 255).astype(np.uint8)
        blend = min(0.88, mix * 0.95)
        return cv2.addWeighted(image, 1.0 - blend, corrected, blend, 0)

    def inpaint_dark_stains(
        self,
        image: np.ndarray,
        strength: float = 0.55
    ) -> np.ndarray:
        """
        Крупные тёмные пятна (окисление, влага): крупномасштабный black-hat + inpaint.
        """
        if strength <= 0.03:
            return image
        gray_u = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        gray = gray_u.astype(np.float32)
        h, w = gray.shape
        ksz = max(19, min(51, (min(h, w) // 14) | 1))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
        smoother = cv2.morphologyEx(gray_u, cv2.MORPH_CLOSE, k).astype(np.float32)
        bh = np.clip(smoother - gray, 0, 255)
        _, mask = cv2.threshold(bh.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        op_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, op_k)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        filt = np.zeros_like(mask)
        max_area = (h * w) // 3
        min_area = max(350, (h * w) // 7500)
        for i in range(1, n):
            a = int(stats[i, cv2.CC_STAT_AREA])
            if min_area <= a <= max_area:
                filt[labels == i] = 255
        if int(filt.sum()) < 700 * 255:
            return image
        rad = max(7, ksz // 3)
        filled = cv2.inpaint(image, filt, rad, cv2.INPAINT_NS)
        mix = min(0.82, 0.34 + 0.48 * float(strength))
        return cv2.addWeighted(image, 1.0 - mix, filled, mix, 0)

    def reduce_grain_nlm(
        self,
        image: np.ndarray,
        strength: float,
        heavy: bool = False,
        archival: bool = False
    ) -> np.ndarray:
        """Сглаживание плёночного зерна и микротрещин (Non-local means), без полной замены кадра."""
        if strength <= 0.02:
            return image

        h_color = float(2.0 + 16.0 * strength)
        if heavy:
            h_color = min(22.0, h_color * 1.12)
        if archival:
            h_color = min(26.0, h_color * 1.18)

        tpl = 9 if archival else 7
        src_win = 35 if archival else 21

        den = cv2.fastNlMeansDenoisingColored(
            image,
            None,
            int(round(h_color)),
            int(round(h_color)),
            tpl,
            src_win,
        )
        mix = float(min(0.78, 0.28 * strength * (1.35 if heavy else 1.0)))
        if archival:
            mix = min(0.88, mix * 1.22)
        return cv2.addWeighted(image, 1.0 - mix, den, mix, 0)

    def auto_remove_scratches(
        self,
        image: np.ndarray,
        strength: float = 0.5,
        extended_lines: bool = False
    ) -> np.ndarray:
        """
        Conservative scratch detection with side-surface and density checks.

        The design is informed by the sparse, multi-directional detector in
        eman003/pixelift (MIT). This OpenCV implementation is adapted for the
        existing RGB uint8 pipeline and intentionally favours precision over recall.
        """
        if strength <= 0.02:
            return image

        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        h, w = gray.shape
        min_dim = min(h, w)
        t = float(np.clip(strength, 0.0, 1.0))
        resolution = min(4.0, max(1.0, max(h, w) / 2000.0))

        line_width = max(3, int(round((3.0 + 4.0 * t) * resolution)))
        if line_width % 2 == 0:
            line_width += 1
        line_length = max(4 * line_width, int(17 * resolution))
        if line_length % 2 == 0:
            line_length += 1

        square = cv2.getStructuringElement(
            cv2.MORPH_RECT, (line_width, line_width)
        )
        opened = cv2.morphologyEx(gray, cv2.MORPH_OPEN, square)
        closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, square)

        angles = (0.0, 22.5, 45.0, 67.5, 90.0, 112.5, 135.0, 157.5)
        openings = []
        closings = []
        side_differences = []

        for angle in angles:
            kernel_size = line_length + line_width + 2
            if kernel_size % 2 == 0:
                kernel_size += 1
            kernel = np.zeros((kernel_size, kernel_size), dtype=np.uint8)
            center = kernel_size // 2
            half = (line_length - 1) / 2.0
            radians = np.deg2rad(angle)
            dx = np.cos(radians) * half
            dy = -np.sin(radians) * half
            p1 = (int(round(center - dx)), int(round(center - dy)))
            p2 = (int(round(center + dx)), int(round(center + dy)))
            cv2.line(kernel, p1, p2, 1, thickness=line_width)

            openings.append(cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel))
            closings.append(cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel))

            # A scratch lies on a locally continuous surface: the luminance
            # on opposite sides of the candidate line should be similar.
            normal_dx = int(round(line_width * np.sin(radians)))
            normal_dy = int(round(line_width * np.cos(radians)))
            transform_plus = np.float32(
                [[1, 0, normal_dx], [0, 1, normal_dy]]
            )
            transform_minus = np.float32(
                [[1, 0, -normal_dx], [0, 1, -normal_dy]]
            )
            plus = cv2.warpAffine(
                gray, transform_plus, (w, h), flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_REPLICATE
            )
            minus = cv2.warpAffine(
                gray, transform_minus, (w, h), flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_REPLICATE
            )
            side_differences.append(np.abs(plus - minus))

        opening_stack = np.stack(openings, axis=0)
        closing_stack = np.stack(closings, axis=0)
        side_stack = np.stack(side_differences, axis=0)
        best_opening = np.argmax(opening_stack, axis=0)
        best_closing = np.argmin(closing_stack, axis=0)

        bright = np.maximum(
            0.0,
            np.minimum(gray - opened, np.max(opening_stack, axis=0) - opened)
        )
        dark = np.maximum(
            0.0,
            np.minimum(closed - gray, closed - np.min(closing_stack, axis=0))
        )
        bright_sides = np.take_along_axis(
            side_stack, best_opening[np.newaxis, :, :], axis=0
        )[0]
        dark_sides = np.take_along_axis(
            side_stack, best_closing[np.newaxis, :, :], axis=0
        )[0]
        bright = np.where(bright_sides < 0.5 * bright + 0.02, bright, 0.0)
        dark = np.where(dark_sides < 0.5 * dark + 0.02, dark, 0.0)

        laplacian = cv2.Laplacian(gray, cv2.CV_32F)
        noise = float(np.median(np.abs(laplacian))) * 1.4826 / 6.0
        bright_threshold = max(0.18 - 0.12 * t, (8.0 - 4.0 * t) * noise)
        # Dark lines are more likely to be real edges (hair, seams, branches),
        # so they require a higher contrast threshold.
        dark_threshold = max(0.32 - 0.20 * t, 8.0 * noise)

        strong = (bright > bright_threshold) | (dark > dark_threshold)
        weak = (bright > bright_threshold * 0.5) | (dark > dark_threshold * 0.5)
        if not np.any(strong) or not np.any(weak):
            return image

        count, labels, _, _ = cv2.connectedComponentsWithStats(
            weak.astype(np.uint8), connectivity=8
        )
        strong_labels = np.unique(labels[strong])
        strong_labels = strong_labels[strong_labels > 0]
        if strong_labels.size == 0:
            return image
        connected_to_strong = np.isin(labels, strong_labels)

        density_size = max(31, min(81, 2 * line_length + 1))
        if density_size % 2 == 0:
            density_size += 1
        density = cv2.boxFilter(
            connected_to_strong.astype(np.float32),
            ddepth=-1,
            ksize=(density_size, density_size),
            normalize=True,
            borderType=cv2.BORDER_REPLICATE,
        )
        mask = (connected_to_strong & (density <= 0.15)).astype(np.uint8) * 255

        fraction = float(np.count_nonzero(mask)) / float(max(1, h * w))
        if fraction <= 0.000002 or fraction > 0.01:
            return image

        mask = cv2.dilate(
            mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            iterations=1,
        )
        radius = max(2, min(9, int(round(line_width / 2.0)) + 1))
        repaired = cv2.inpaint(image, mask, radius, cv2.INPAINT_TELEA)
        blend = min(0.42, t * 0.65)
        return cv2.addWeighted(image, 1.0 - blend, repaired, blend, 0)

    def remove_dust_and_spots(
        self,
        image: np.ndarray,
        strength: float = 0.3
    ) -> np.ndarray:
        """Remove only isolated, high-contrast specks; preserve continuous texture."""
        if strength <= 0.02:
            return image

        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        median = cv2.medianBlur(gray, 3)
        residual = cv2.absdiff(gray, median).astype(np.float32)
        threshold = max(22.0, float(np.percentile(residual, 99.7)))
        candidates = (residual >= threshold).astype(np.uint8) * 255

        h, w = gray.shape
        count, labels, stats, _ = cv2.connectedComponentsWithStats(candidates, 8)
        mask = np.zeros_like(candidates)
        max_speck_area = max(12, int(h * w * 0.000015))
        for idx in range(1, count):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            cw = int(stats[idx, cv2.CC_STAT_WIDTH])
            ch = int(stats[idx, cv2.CC_STAT_HEIGHT])
            if 1 <= area <= max_speck_area and max(cw, ch) <= 18:
                mask[labels == idx] = 255

        fraction = float(np.count_nonzero(mask)) / float(max(1, h * w))
        if fraction <= 0.000001 or fraction > 0.002:
            return image

        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), 1)
        repaired = cv2.inpaint(image, mask, 2, cv2.INPAINT_TELEA)
        mix = min(0.55, float(strength) * 0.6)
        return cv2.addWeighted(image, 1.0 - mix, repaired, mix, 0)

    def manual_inpaint(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        radius: int = 5,
        method: str = 'telea'
    ) -> np.ndarray:
        """
        Ручной inpaint по маске пользователя.

        Args:
            image: Входное изображение
            mask: Маска области для восстановления (255 = восстанавливать)
            radius: Радиус для inpaint
            method: 'telea' или 'ns' (Navier-Stokes)

        Returns:
            Восстановленное изображение
        """
        if mask is None or mask.max() == 0:
            return image

        # Убеждаемся, что маска правильного формата
        if len(mask.shape) == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_RGB2GRAY)

        _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

        inpaint_method = cv2.INPAINT_TELEA if method == 'telea' else cv2.INPAINT_NS

        return cv2.inpaint(image, binary_mask, radius, inpaint_method)

    def smart_fill(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        sample_region: Optional[Tuple[int, int, int, int]] = None
    ) -> np.ndarray:
        """
        Умное заполнение области на основе соседних текстур.

        Args:
            image: Входное изображение
            mask: Маска области для заполнения
            sample_region: Область для взятия образца текстуры (x, y, w, h)

        Returns:
            Восстановленное изображение
        """
        if mask is None or mask.max() == 0:
            return image

        # Если указана область образца, используем её
        if sample_region:
            x, y, w, h = sample_region
            sample = image[y:y+h, x:x+w]

            # Создаём паттерн из образца
            result = image.copy()
            mask_indices = np.where(mask > 127)

            for i in range(0, len(mask_indices[0]), 10):
                py, px = mask_indices[0][i], mask_indices[1][i]

                # Берём случайный патч из образца
                patch_size = 15
                sx = np.random.randint(0, max(1, w - patch_size))
                sy = np.random.randint(0, max(1, h - patch_size))
                patch = sample[sy:sy+patch_size, sx:sx+patch_size]

                # Вставляем патч
                for dy in range(patch_size):
                    for dx in range(patch_size):
                        ny, nx = py + dy - patch_size//2, px + dx - patch_size//2
                        if 0 <= ny < result.shape[0] and 0 <= nx < result.shape[1]:
                            if mask[ny, nx] > 127:
                                result[ny, nx] = patch[dy, dx]

            # Финальный inpaint для сглаживания
            return cv2.inpaint(result, mask, 3, cv2.INPAINT_TELEA)

        # Иначе используем стандартный inpaint
        return self.manual_inpaint(image, mask)


# ============================================================================
# POST PROCESSOR - Финальная обработка
# ============================================================================

class PostProcessor:
    """
    Финальная обработка: резкость, контраст, цветокоррекция.
    """

    @staticmethod
    def archival_tone_lift(image: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
        """Мягкое выравнивание тонов по яркости (CLAHE по L) для выбитых теней/светов на архивных снимках."""
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(
            clipLimit=max(1.2, min(3.0, clip_limit)),
            tileGridSize=(8, 8),
        )
        l2 = clahe.apply(l)
        return cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2RGB)

    @staticmethod
    def sharpen(image: np.ndarray, strength: float = 0.3) -> np.ndarray:
        """Увеличение резкости через Unsharp Mask"""
        if strength <= 0:
            return image

        blurred = cv2.GaussianBlur(image, (0, 0), 3)
        sharpened = cv2.addWeighted(image, 1 + strength, blurred, -strength, 0)

        return np.clip(sharpened, 0, 255).astype(np.uint8)

    @staticmethod
    def enhance_contrast(image: np.ndarray, strength: float = 1.1) -> np.ndarray:
        """Улучшение контраста через CLAHE"""
        if strength == 1.0:
            return image

        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)

        # CLAHE
        clip_limit = 2.0 * (strength - 0.9)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        l = clahe.apply(l)

        lab = cv2.merge([l, a, b])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    @staticmethod
    def correct_colors(image: np.ndarray) -> np.ndarray:
        """Автоматическая цветокоррекция"""
        # Gray World assumption
        result = image.astype(np.float32)
        avg_r = result[:, :, 0].mean()
        avg_g = result[:, :, 1].mean()
        avg_b = result[:, :, 2].mean()

        avg_gray = (avg_r + avg_g + avg_b) / 3

        if avg_gray > 0:
            result[:, :, 0] *= avg_gray / avg_r if avg_r > 0 else 1
            result[:, :, 1] *= avg_gray / avg_g if avg_g > 0 else 1
            result[:, :, 2] *= avg_gray / avg_b if avg_b > 0 else 1

        return np.clip(result, 0, 255).astype(np.uint8)

    @staticmethod
    def reduce_noise(image: np.ndarray, strength: float = 0.3) -> np.ndarray:
        """Шумоподавление"""
        if strength <= 0:
            return image

        h = int(10 * strength)
        return cv2.fastNlMeansDenoisingColored(image, None, h, h, 7, 21)


# ============================================================================
# PHOTO AUTO ANALYZER - Оценка снимка и маска для точечной ретуши (OpenCV)
# ============================================================================


@dataclass
class PhotoAnalysisReport:
    """Краткие метрики и эвристики для автонастройки конвейера."""

    moire_hint: float
    grain_score: float
    blur_score: float
    bright_frac: float
    dark_score: float
    vert_band_score: float
    sharpness_var: float
    suggested_halftone: bool
    suggested_heavy: bool
    summary_lines: List[str]


class PhotoAutoAnalyzer:
    """Лёгкий анализ без нейросетей: зерно, полосы, пятна, «мягкость» кадра."""

    @staticmethod
    def analyze(image: np.ndarray) -> PhotoAnalysisReport:
        if image is None or len(image.shape) < 2:
            return PhotoAnalysisReport(
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False, False, ["Нет изображения"]
            )

        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape
        max_side = 640.0
        scale = min(1.0, max_side / float(max(h, w)))
        if scale < 1.0:
            small = cv2.resize(
                gray,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_AREA,
            )
        else:
            small = gray

        sm = small.astype(np.float32)
        lap = cv2.Laplacian(small, cv2.CV_64F)
        sharp_var = float(lap.var())
        blur_score = float(1.0 - min(1.0, sharp_var / 180.0))

        gblur = cv2.GaussianBlur(sm, (0, 0), sigmaX=1.2)
        resid = np.abs(sm - gblur)
        grain_score = float(min(1.0, float(np.mean(resid)) / 18.0))

        moire_hint = 0.0
        try:
            ch, cw = small.shape
            cp = int(min(256, ch, cw))
            if cp >= 32:
                y0 = (ch - cp) // 2
                x0 = (cw - cp) // 2
                crop = small[y0 : y0 + cp, x0 : x0 + cp]
                f = np.fft.fftshift(np.fft.fft2(crop))
                mag = np.abs(f).astype(np.float64)
                mag[mag.shape[0] // 2, mag.shape[1] // 2] = 0.0
                cy, cx = cp // 2, cp // 2
                yy, xx = np.ogrid[:cp, :cp]
                r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2).astype(np.float64)
                ring = (r > cp * 0.08) & (r < cp * 0.42)
                core = r < cp * 0.05
                e_ring = float(np.mean(mag[ring])) + 1e-9
                e_core = float(np.mean(mag[core])) + 1e-9
                moire_hint = float(min(1.0, (e_ring / e_core) / 6.0))
        except Exception:
            moire_hint = 0.0

        col_means = np.mean(small, axis=0)
        row_means = np.mean(small, axis=1)
        col_std = float(np.std(col_means))
        row_std = float(np.std(row_means)) + 1e-6
        vert_ratio = col_std / row_std
        vert_band_score = float(np.clip((vert_ratio - 1.0) * 0.5, 0.0, 1.0))

        p99 = float(np.percentile(small, 99))
        bright_frac = float(np.mean(small >= max(220.0, p99 - 8.0)))

        ks = max(7, min(23, min(small.shape) // 50))
        if ks % 2 == 0:
            ks += 1
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
        close = cv2.morphologyEx(small, cv2.MORPH_CLOSE, k).astype(np.float32)
        bh = np.clip(close - sm, 0, 255)
        dark_score = float(min(1.0, float(np.mean(bh > 12.0)) * 10.0))

        # Grain and scan bands are not evidence of a halftone screen. The
        # frequency-domain reduction is only enabled for a clear periodic pattern.
        suggested_halftone = moire_hint > 0.34
        suggested_heavy = (
            blur_score > 0.48
            or bright_frac > 0.055
            or dark_score > 0.14
            or grain_score > 0.4
            or vert_band_score > 0.45
        )

        lines: List[str] = []
        if suggested_halftone:
            lines.append("• Сетка / растр / полосы — режим подавления растра")
        if suggested_heavy:
            lines.append("• Сильные повреждения — усиленная реставрация")
        if blur_score > 0.45:
            lines.append("• Кадр мягкий — будет усилен SR")
        if dark_score > 0.12:
            lines.append("• Заметные тёмные пятна")
        if bright_frac > 0.05:
            lines.append("• Пересветы / потери эмульсии")
        if not lines:
            lines.append("• Дефекты умеренные — стандартный конвейер")

        return PhotoAnalysisReport(
            moire_hint=moire_hint,
            grain_score=grain_score,
            blur_score=blur_score,
            bright_frac=bright_frac,
            dark_score=dark_score,
            vert_band_score=vert_band_score,
            sharpness_var=sharp_var,
            suggested_halftone=suggested_halftone,
            suggested_heavy=suggested_heavy,
            summary_lines=lines,
        )

    @staticmethod
    def refine_config(config: ProcessingConfig, rep: PhotoAnalysisReport) -> None:
        """Подстраивает параметры перед полным конвейером (режим «одна кнопка»)."""
        if rep.suggested_halftone:
            config.halftone_moire_reduce = True
        if rep.suggested_heavy:
            config.heavy_damage_restore = True
            # Do not silently re-enable heuristic scratch repainting here.
            # A learned damage segmenter is required before this can be automatic.
        if rep.grain_score > 0.32:
            config.denoise_strength = max(float(config.denoise_strength), 0.42)
        if rep.blur_score > 0.42:
            config.sr_enabled = True
            config.sr_scale = max(int(config.sr_scale), 2)
        if rep.dark_score > 0.15 or rep.bright_frac > 0.06:
            config.heavy_damage_restore = True

    @staticmethod
    def build_touchup_mask(
        image: np.ndarray, rep: PhotoAnalysisReport
    ) -> Optional[np.ndarray]:
        """Маска ярких выбитых участков и тёмных пятен для локального inpaint."""
        if not rep.suggested_heavy and rep.bright_frac < 0.04 and rep.dark_score < 0.12:
            return None

        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        ih, iw = gray.shape
        max_side = 1600
        if max(ih, iw) > max_side:
            sc = max_side / float(max(ih, iw))
            nh, nw = int(ih * sc), int(iw * sc)
            small = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
        else:
            small = gray

        sh, sw = small.shape[:2]
        p98 = float(np.percentile(small, 98))
        bright = (small >= max(215.0, p98 + 1.5)).astype(np.uint8) * 255

        ks = max(9, min(31, min(sh, sw) // 60))
        if ks % 2 == 0:
            ks += 1
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
        smoother = cv2.morphologyEx(small, cv2.MORPH_CLOSE, k).astype(np.float32)
        bh = np.clip(smoother - small.astype(np.float32), 0, 255)
        _, dm = cv2.threshold(
            bh.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        mask_s = cv2.bitwise_or(bright, dm)
        mask_s = cv2.morphologyEx(
            mask_s,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        )

        if max(ih, iw) > max_side:
            mask = cv2.resize(mask_s, (iw, ih), interpolation=cv2.INTER_NEAREST)
        else:
            mask = mask_s

        pixels = int((mask > 0).sum())
        area = ih * iw
        if pixels < 1200 or pixels > int(area * 0.12):
            return None
        return mask


# ============================================================================
# IMAGE PROCESSOR - Главный класс обработки
# ============================================================================

class ImageProcessor:
    """
    Главный класс для обработки изображений.
    Координирует все этапы восстановления.
    """

    def __init__(self, config: ProcessingConfig):
        self.config = config
        self.model_manager = ModelManager()

        # Инициализация компонентов
        self.face_detector = FaceDetector(
            self.model_manager,
            config.use_gpu
        )
        self.face_restorer = FaceRestorer(
            self.model_manager,
            config.use_gpu
        )
        self.colorizer = Colorizer(
            self.model_manager,
            config.use_gpu
        )
        self.sr = SuperResolution(
            self.model_manager,
            config.use_gpu
        )
        self.defect_remover = DefectRemover()
        self.post_processor = PostProcessor()

        # Очередь для асинхронной обработки
        self.processing_queue = queue.Queue()
        self.result_callback: Optional[Callable] = None
        self.last_analysis_report: Optional[PhotoAnalysisReport] = None

    def process(
        self,
        image: np.ndarray,
        progress_callback: Optional[Callable[[int, str], None]] = None
    ) -> np.ndarray:
        """
        Полная обработка изображения.

        Args:
            image: Входное изображение
            progress_callback: Функция обратного вызова для прогресса

        Returns:
            Обработанное изображение
        """
        result = image.copy()
        total_steps = 6

        def report_progress(step: int, message: str):
            if progress_callback:
                progress_callback(int(step / total_steps * 100), message)
            logger.info(f"Шаг {step}/{total_steps}: {message}")

        rep = PhotoAutoAnalyzer.analyze(image)
        self.last_analysis_report = rep

        if self.config.auto_vision_touchup:
            if progress_callback:
                progress_callback(0, "Автооценка снимка и точечная ретушь...")
            mask = PhotoAutoAnalyzer.build_touchup_mask(image, rep)
            if mask is not None:
                logger.info("Точечный inpaint по автоматической маске дефектов")
                result = self.apply_manual_inpaint(result, mask)

        # Шаг 1: Препроцессинг
        report_progress(1, "Препроцессинг...")
        result = self._preprocess(result)

        # Шаг 2: Удаление дефектов
        report_progress(2, "Удаление дефектов...")
        result = self._remove_defects(result)

        # Шаг 3: Восстановление лиц
        report_progress(3, "Восстановление лиц...")
        result = self._restore_faces(result)

        # Шаг 4: Колоризация
        report_progress(4, "Колоризация...")
        result = self._colorize(result)

        # Шаг 5: Super Resolution
        report_progress(5, "Повышение разрешения...")
        result = self._super_resolution(result)

        # Шаг 6: Постобработка
        report_progress(6, "Финальная обработка...")
        result = self._postprocess(result)

        return result

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        """Препроцессинг"""
        if self.config.archival_max_quality:
            return self.post_processor.archival_tone_lift(image, clip_limit=1.55)
        if self.config.heavy_damage_restore:
            return self.post_processor.archival_tone_lift(image, clip_limit=1.35)
        return image

    def _remove_defects(self, image: np.ndarray) -> np.ndarray:
        """Удаление дефектов"""
        result = image.copy()
        heavy = self.config.heavy_damage_restore

        if self.config.halftone_moire_reduce:
            mo_mix = min(
                0.58,
                0.32 + 0.28 * float(self.config.scratch_removal_strength),
            )
            result = self.defect_remover.reduce_halftone_screen(result, strength=mo_mix)
            if self.config.archival_max_quality:
                sp_mix = min(
                    0.62,
                    0.34 + 0.32 * float(self.config.scratch_removal_strength),
                )
                result = self.defect_remover.reduce_moire_spectral(result, strength=sp_mix)

        # The former automatic bright/dark-region and column-average heuristics
        # repainted real clothing, flowers, branches and other high-contrast
        # content on archival prints. Keep them out of the unattended pipeline;
        # dedicated damage segmentation/inpainting will replace them.

        if self.config.scratch_removal_strength > 0:
            result = self.defect_remover.auto_remove_scratches(
                result,
                self.config.scratch_removal_strength,
                extended_lines=heavy,
            )

        if self.config.denoise_strength > 0:
            spot_w = float(self.config.denoise_strength)
            if heavy:
                spot_w = min(1.0, spot_w * 0.92)
            result = self.defect_remover.remove_dust_and_spots(result, spot_w)
            if heavy or self.config.denoise_strength >= 0.18:
                result = self.defect_remover.reduce_grain_nlm(
                    result,
                    self.config.denoise_strength,
                    heavy=heavy,
                    archival=self.config.archival_max_quality,
                )

        return result

    def _restore_faces(self, image: np.ndarray) -> np.ndarray:
        """Восстановление лиц"""
        # Детекция лиц
        faces = self.face_detector.detect(image)

        if not faces:
            return image

        # FaceRestorer models must be loaded explicitly before inference.
        # Previously this loader existed but was never called by the pipeline,
        # so detected faces could silently pass through unchanged.
        if not self.face_restorer.load_models():
            logger.warning("Модели восстановления лиц недоступны; сохраняю оригинальные лица")
            return image

        result = image.copy()

        for face in faces:
            x, y, w, h = face.bbox

            # Расширяем bbox на 20%
            pad_w = int(w * 0.2)
            pad_h = int(h * 0.2)

            x1 = max(0, x - pad_w)
            y1 = max(0, y - pad_h)
            x2 = min(image.shape[1], x + w + pad_w)
            y2 = min(image.shape[0], y + h + pad_h)

            # Извлекаем лицо
            face_crop = image[y1:y2, x1:x2].copy()
            face.face_crop = face_crop

            # Определяем режим восстановления на основе размера
            mode = self._get_face_restoration_mode(face)

            # Восстанавливаем
            restored = self.face_restorer.restore_face(
                face_crop,
                mode,
                self.config.face_restoration_strength,
                self.config.codeformer_fidelity
            )

            # Вставляем обратно с плавным переходом
            result = self._blend_face_back(
                result,
                restored,
                (x1, y1, x2 - x1, y2 - y1),
                (x, y, w, h)
            )

        return result

    def _get_face_restoration_mode(self, face: FaceInfo) -> FaceRestorationMode:
        """Определить режим восстановления для конкретного лица"""
        # Avoid blending two generative restorers on uncertain archival faces.
        # Select one conservative model per face-size band.
        if face.size_category == "small":
            return FaceRestorationMode.CODEFORMER_ONLY

        if face.size_category == "large":
            return FaceRestorationMode.GFPGAN_ONLY

        # По умолчанию - сбалансированный
        return self.config.face_restoration_mode

    def _blend_face_back(
        self,
        image: np.ndarray,
        restored_face: np.ndarray,
        outer_bbox: Tuple[int, int, int, int],
        inner_bbox: Tuple[int, int, int, int]
    ) -> np.ndarray:
        """Вставить восстановленное лицо с плавным переходом"""
        result = image.copy()
        x, y, w, h = outer_bbox

        # Resize если размеры не совпадают
        if restored_face.shape[0] != h or restored_face.shape[1] != w:
            restored_face = cv2.resize(restored_face, (w, h))

        # Создаём маску для плавного перехода
        mask = np.zeros((h, w), dtype=np.float32)

        ix, iy, iw, ih = inner_bbox
        ix = ix - x
        iy = iy - y

        # Внутренняя область (полная замена)
        cv2.rectangle(mask, (ix, iy), (ix + iw, iy + ih), 1.0, -1)

        # Размытие краёв маски
        blur_size = max(15, min(iw, ih) // 4)
        mask = cv2.GaussianBlur(mask, (blur_size | 1, blur_size | 1), 0)

        # Blend
        for c in range(3):
            result[y:y+h, x:x+w, c] = (
                image[y:y+h, x:x+w, c] * (1 - mask) +
                restored_face[:, :, c] * mask
            )

        return result.astype(np.uint8)

    def _colorize(self, image: np.ndarray) -> np.ndarray:
        """Колоризация"""
        if not self.colorizer.load_model(self.config.colorization_mode):
            return image

        return self.colorizer.colorize(
            image,
            self.config.colorization_strength,
            self.config.saturation_boost,
        )

    def _super_resolution(self, image: np.ndarray) -> np.ndarray:
        """Повышение разрешения"""
        if not self.config.sr_enabled:
            return image

        if not self.sr.load_model(self.config.sr_scale):
            return image

        if self.config.archival_max_quality:
            tile_sz, ov = 1024, 72
        else:
            tile_sz, ov = 512, 32
        return self.sr.upscale(
            image,
            self.config.sr_scale,
            tile_size=tile_sz,
            overlap=ov,
        )

    def _postprocess(self, image: np.ndarray) -> np.ndarray:
        """Постобработка"""
        result = image.copy()

        # Резкость
        if self.config.sharpen_strength > 0:
            result = self.post_processor.sharpen(
                result,
                self.config.sharpen_strength
            )

        # Контраст
        if self.config.contrast_enhance != 1.0:
            result = self.post_processor.enhance_contrast(
                result,
                self.config.contrast_enhance
            )

        return result

    def apply_manual_inpaint(
        self,
        image: np.ndarray,
        mask: np.ndarray
    ) -> np.ndarray:
        """Применить ручной inpaint (радиус и метод зависят от площади маски)."""
        if mask is None or mask.max() == 0:
            return image
        m = mask if len(mask.shape) == 2 else cv2.cvtColor(mask, cv2.COLOR_RGB2GRAY)
        _, bin_m = cv2.threshold(m, 127, 255, cv2.THRESH_BINARY)
        pixels = int((bin_m > 0).sum())
        h, w = image.shape[:2]
        area_ratio = pixels / float(h * w) if h * w else 0.0

        if area_ratio > 0.015 or pixels > 12000:
            radius = int(min(38, max(10, np.sqrt(pixels) / 12.0)))
            out = self.defect_remover.manual_inpaint(
                image, bin_m, radius=radius, method='ns'
            )
            out = self.defect_remover.manual_inpaint(
                out, bin_m, radius=max(4, radius // 2), method='telea'
            )
            return out

        return self.defect_remover.manual_inpaint(
            image, bin_m, radius=7, method='telea'
        )


# ============================================================================
# GUI APPLICATION - Главный интерфейс
# ============================================================================

class HeritageRestoreApp:
    """
    GUI приложение на CustomTkinter.
    """

    def __init__(self):
        # Инициализация темы
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        # Создаём главное окно
        self.root = ctk.CTk()
        self.root.title("LebedevZai Heritage Restore v10.0")
        self.root.geometry("1400x900")
        self.root.minsize(1200, 700)

        # Состояние приложения
        self.state = AppState()
        self.config = ProcessingConfig()
        self.processor: Optional[ImageProcessor] = None
        self._last_analysis_report: Optional[PhotoAnalysisReport] = None

        # Создание интерфейса
        self._create_menu()
        self._create_main_layout()

        # Привязка событий
        self._bind_events()

        # Инициализация процессора
        self._init_processor()

        self.root.after(350, self._show_welcome_for_dad)

    def _create_menu(self):
        """Создание меню"""
        # Меню будет создано через tkinter Menu
        menubar = tk.Menu(self.root)

        # Меню Файл
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Открыть...", command=self._open_file, accelerator="Ctrl+O")
        file_menu.add_command(label="Сохранить...", command=self._save_file, accelerator="Ctrl+S")
        file_menu.add_separator()
        file_menu.add_command(
            label="Скачать нейросети с интернета…",
            command=self._download_models_clicked,
        )
        file_menu.add_separator()
        file_menu.add_command(label="Выход", command=self.root.quit)
        menubar.add_cascade(label="Файл", menu=file_menu)

        # Меню Правка
        edit_menu = tk.Menu(menubar, tearoff=0)
        edit_menu.add_command(label="Отменить", command=self._undo, accelerator="Ctrl+Z")
        edit_menu.add_command(label="Повторить", command=self._redo, accelerator="Ctrl+Y")
        edit_menu.add_separator()
        edit_menu.add_command(label="Сбросить", command=self._reset_image)
        menubar.add_cascade(label="Правка", menu=edit_menu)

        # Меню Обработка
        process_menu = tk.Menu(menubar, tearoff=0)
        process_menu.add_command(
            label="Восстановить автоматически (рекомендуется)",
            command=self._process_one_click_restore,
            accelerator="F6",
        )
        process_menu.add_command(label="Полная обработка", command=self._process_full, accelerator="F5")
        process_menu.add_command(label="Восстановить лица", command=self._process_faces_only)
        process_menu.add_command(label="Колоризация", command=self._process_colorize_only)
        process_menu.add_command(label="Super Resolution", command=self._process_sr_only)
        menubar.add_cascade(label="Обработка", menu=process_menu)

        # Меню Справка
        help_menu = tk.Menu(menubar, tearoff=0)
        help_menu.add_command(label="О программе", command=self._show_about)
        menubar.add_cascade(label="Справка", menu=help_menu)

        self.root.config(menu=menubar)

    def _create_main_layout(self):
        """Создание основного макета"""
        # Главный контейнер
        self.main_container = ctk.CTkFrame(self.root)
        self.main_container.pack(fill="both", expand=True, padx=5, pady=5)

        # Левая панель - инструменты
        self._create_left_panel()

        # Центральная область - изображение
        self._create_center_panel()

        # Правая панель - настройки
        self._create_right_panel()

    def _create_left_panel(self):
        """Создание левой панели с инструментами"""
        self.left_panel = ctk.CTkFrame(self.main_container, width=200)
        self.left_panel.pack(side="left", fill="y", padx=(0, 5))
        self.left_panel.pack_propagate(False)

        # Заголовок
        title = ctk.CTkLabel(
            self.left_panel,
            text="Инструменты",
            font=("", 16, "bold")
        )
        title.pack(pady=10)

        self.download_models_btn = ctk.CTkButton(
            self.left_panel,
            text="Скачать нейросети\n(нужен интернет)",
            font=("", 13, "bold"),
            height=52,
            command=self._download_models_clicked,
        )
        self.download_models_btn.pack(fill="x", padx=10, pady=(0, 8))

        auto_frame = ctk.CTkFrame(self.left_panel)
        auto_frame.pack(fill="x", padx=10, pady=8)

        ctk.CTkLabel(
            auto_frame,
            text="Автоматика",
            font=("", 12, "bold"),
        ).pack(anchor="w", pady=(4, 6))

        ctk.CTkLabel(
            auto_frame,
            text=(
                "Ручные кисть и лассо убраны: программа сама "
                "оценивает снимок (зерно, полосы, пятна) и при "
                "«Восстановить автоматически» подстраивает режимы.\n\n"
                "Перед конвейером выполняется точечная ретушь по "
                "автоматической маске (можно отключить справа внизу)."
            ),
            wraplength=178,
            justify="left",
        ).pack(anchor="w")

        # Информация об изображении
        info_frame = ctk.CTkFrame(self.left_panel)
        info_frame.pack(fill="x", padx=10, pady=10, side="bottom")

        self.info_label = ctk.CTkLabel(
            info_frame,
            text="Нет изображения",
            wraplength=180
        )
        self.info_label.pack(pady=10)

    def _create_center_panel(self):
        """Создание центральной панели с изображением"""
        self.center_panel = ctk.CTkFrame(self.main_container)
        self.center_panel.pack(side="left", fill="both", expand=True, padx=5)

        # Заголовок с кнопками просмотра
        view_frame = ctk.CTkFrame(self.center_panel)
        view_frame.pack(fill="x", pady=5)

        self.view_label = ctk.CTkLabel(view_frame, text="Просмотр", font=("", 14, "bold"))
        self.view_label.pack(side="left", padx=10)

        self.one_click_btn = ctk.CTkButton(
            view_frame,
            text="Восстановить автоматически",
            font=("", 17, "bold"),
            height=44,
            width=320,
            command=self._process_one_click_restore,
        )
        self.one_click_btn.pack(side="left", padx=(8, 16))

        # Кнопки масштабирования
        zoom_frame = ctk.CTkFrame(view_frame)
        zoom_frame.pack(side="right", padx=10)

        ctk.CTkButton(zoom_frame, text="-", width=30, command=self._zoom_out).pack(side="left", padx=2)
        self.zoom_label = ctk.CTkLabel(zoom_frame, text="100%")
        self.zoom_label.pack(side="left", padx=5)
        ctk.CTkButton(zoom_frame, text="+", width=30, command=self._zoom_in).pack(side="left", padx=2)
        ctk.CTkButton(zoom_frame, text="Fit", width=30, command=self._zoom_fit).pack(side="left", padx=2)

        # Холст для изображения
        canvas_frame = ctk.CTkFrame(self.center_panel)
        canvas_frame.pack(fill="both", expand=True, pady=5)

        # Создаём Canvas с полосами прокрутки
        self.canvas = tk.Canvas(
            canvas_frame,
            bg="#2b2b2b",
            highlightthickness=0
        )

        self.h_scrollbar = ctk.CTkScrollbar(
            canvas_frame,
            orientation="horizontal",
            command=self.canvas.xview
        )
        self.v_scrollbar = ctk.CTkScrollbar(
            canvas_frame,
            orientation="vertical",
            command=self.canvas.yview
        )

        self.canvas.configure(
            xscrollcommand=self.h_scrollbar.set,
            yscrollcommand=self.v_scrollbar.set
        )

        # Размещение
        self.v_scrollbar.pack(side="right", fill="y")
        self.h_scrollbar.pack(side="bottom", fill="x")
        self.canvas.pack(side="left", fill="both", expand=True)

        # Индикатор прогресса
        self.progress_frame = ctk.CTkFrame(self.center_panel)
        self.progress_frame.pack(fill="x", pady=5)

        self.progress_bar = ctk.CTkProgressBar(self.progress_frame)
        self.progress_bar.pack(fill="x", padx=10, pady=5)

        self.progress_label = ctk.CTkLabel(self.progress_frame, text="Готов")
        self.progress_label.pack(pady=2)

        # Инициализация переменных для изображения
        self.photo_image = None

    def _create_right_panel(self):
        """Создание правой панели с настройками"""
        self.right_panel = ctk.CTkScrollableFrame(self.main_container, width=280)
        self.right_panel.pack(side="right", fill="y", padx=(5, 0))

        # Заголовок
        title = ctk.CTkLabel(
            self.right_panel,
            text="Настройки",
            font=("", 16, "bold")
        )
        title.pack(pady=10)

        # === Восстановление лиц ===
        face_frame = ctk.CTkFrame(self.right_panel)
        face_frame.pack(fill="x", padx=5, pady=5)

        ctk.CTkLabel(
            face_frame,
            text="Восстановление лиц",
            font=("", 13, "bold")
        ).pack(anchor="w", padx=10, pady=5)

        # Режим восстановления
        self.face_mode_var = ctk.StringVar(value="hybrid_balanced")

        modes = [
            ("hybrid_balanced", "Гибрид (сбалансированный)"),
            ("hybrid_codeformer", "Гибрид (CodeFormer bias)"),
            ("hybrid_gfpgan", "Гибрид (GFPGAN bias)"),
            ("codeformer", "Только CodeFormer"),
            ("gfpgan", "Только GFPGAN"),
        ]

        for mode_id, mode_name in modes:
            ctk.CTkRadioButton(
                face_frame,
                text=mode_name,
                variable=self.face_mode_var,
                value=mode_id
            ).pack(anchor="w", padx=10, pady=2)

        # Сила восстановления
        ctk.CTkLabel(face_frame, text="Сила восстановления:").pack(anchor="w", padx=10, pady=(10, 0))

        self.face_strength_slider = ctk.CTkSlider(face_frame, from_=0, to=1)
        self.face_strength_slider.set(0.7)
        self.face_strength_slider.pack(fill="x", padx=10, pady=5)

        # CodeFormer fidelity
        ctk.CTkLabel(face_frame, text="CodeFormer fidelity:").pack(anchor="w", padx=10)

        self.fidelity_slider = ctk.CTkSlider(face_frame, from_=0, to=1)
        self.fidelity_slider.set(0.9)
        self.fidelity_slider.pack(fill="x", padx=10, pady=5)

        # === Колоризация ===
        color_frame = ctk.CTkFrame(self.right_panel)
        color_frame.pack(fill="x", padx=5, pady=5)

        ctk.CTkLabel(
            color_frame,
            text="Колоризация",
            font=("", 13, "bold")
        ).pack(anchor="w", padx=10, pady=5)

        # Режим колоризации
        self.color_mode_var = ctk.StringVar(value="ddcolor")

        for mode_id, mode_name in [("ddcolor", "DDColor"), ("deoldify", "DeOldify")]:
            ctk.CTkRadioButton(
                color_frame,
                text=mode_name,
                variable=self.color_mode_var,
                value=mode_id
            ).pack(anchor="w", padx=10, pady=2)

        # Сила колоризации
        ctk.CTkLabel(color_frame, text="Сила колоризации:").pack(anchor="w", padx=10, pady=(10, 0))

        self.color_strength_slider = ctk.CTkSlider(color_frame, from_=0, to=1)
        self.color_strength_slider.set(0.8)
        self.color_strength_slider.pack(fill="x", padx=10, pady=5)

        # Насыщенность
        ctk.CTkLabel(color_frame, text="Насыщенность:").pack(anchor="w", padx=10)

        self.saturation_slider = ctk.CTkSlider(color_frame, from_=0.5, to=2)
        self.saturation_slider.set(1.1)
        self.saturation_slider.pack(fill="x", padx=10, pady=5)

        # === Super Resolution ===
        sr_frame = ctk.CTkFrame(self.right_panel)
        sr_frame.pack(fill="x", padx=5, pady=5)

        ctk.CTkLabel(
            sr_frame,
            text="Super Resolution",
            font=("", 13, "bold")
        ).pack(anchor="w", padx=10, pady=5)

        # Включение SR
        self.sr_enabled_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            sr_frame,
            text="Включить",
            variable=self.sr_enabled_var
        ).pack(anchor="w", padx=10, pady=2)

        # Масштаб
        self.sr_scale_var = ctk.IntVar(value=2)

        for scale in [2, 4]:
            ctk.CTkRadioButton(
                sr_frame,
                text=f"x{scale}",
                variable=self.sr_scale_var,
                value=scale
            ).pack(anchor="w", padx=10, pady=2)

        # === Удаление дефектов ===
        defect_frame = ctk.CTkFrame(self.right_panel)
        defect_frame.pack(fill="x", padx=5, pady=5)

        ctk.CTkLabel(
            defect_frame,
            text="Удаление дефектов",
            font=("", 13, "bold")
        ).pack(anchor="w", padx=10, pady=5)

        ctk.CTkLabel(defect_frame, text="Сила удаления царапин:").pack(anchor="w", padx=10)

        self.scratch_slider = ctk.CTkSlider(defect_frame, from_=0, to=1)
        self.scratch_slider.set(0.0)
        self.scratch_slider.pack(fill="x", padx=10, pady=5)

        ctk.CTkLabel(defect_frame, text="Шумоподавление:").pack(anchor="w", padx=10)

        self.denoise_slider = ctk.CTkSlider(defect_frame, from_=0, to=1)
        self.denoise_slider.set(0.3)
        self.denoise_slider.pack(fill="x", padx=10, pady=5)

        self.heavy_damage_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(
            defect_frame,
            text="Сильные повреждения (трещины, потери, зерно)",
            variable=self.heavy_damage_var,
        ).pack(anchor="w", padx=10, pady=(2, 4))

        self.halftone_moire_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(
            defect_frame,
            text="Сетка / газета (moiré, скан с растра)",
            variable=self.halftone_moire_var,
        ).pack(anchor="w", padx=10, pady=(2, 8))

        # === Постобработка ===
        post_frame = ctk.CTkFrame(self.right_panel)
        post_frame.pack(fill="x", padx=5, pady=5)

        ctk.CTkLabel(
            post_frame,
            text="Постобработка",
            font=("", 13, "bold")
        ).pack(anchor="w", padx=10, pady=5)

        ctk.CTkLabel(post_frame, text="Резкость:").pack(anchor="w", padx=10)

        self.sharpen_slider = ctk.CTkSlider(post_frame, from_=0, to=1)
        self.sharpen_slider.set(0.3)
        self.sharpen_slider.pack(fill="x", padx=10, pady=5)

        ctk.CTkLabel(post_frame, text="Контраст:").pack(anchor="w", padx=10)

        self.contrast_slider = ctk.CTkSlider(post_frame, from_=0.5, to=2)
        self.contrast_slider.set(1.1)
        self.contrast_slider.pack(fill="x", padx=10, pady=5)

        # === Производительность ===
        perf_frame = ctk.CTkFrame(self.right_panel)
        perf_frame.pack(fill="x", padx=5, pady=5)

        ctk.CTkLabel(
            perf_frame,
            text="Производительность",
            font=("", 13, "bold")
        ).pack(anchor="w", padx=10, pady=5)

        self.archival_max_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(
            perf_frame,
            text="Архив: макс. качество (больше RAM/время, меньше швов SR)",
            variable=self.archival_max_var,
        ).pack(anchor="w", padx=10, pady=(2, 4))

        self.gpu_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            perf_frame,
            text="Использовать GPU",
            variable=self.gpu_var
        ).pack(anchor="w", padx=10, pady=2)

        self.auto_vision_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(
            perf_frame,
            text="Автооценка снимка и точечная ретушь (OpenCV)",
            variable=self.auto_vision_var,
        ).pack(anchor="w", padx=10, pady=(4, 2))

    def _bind_events(self):
        """Привязка событий"""
        # Клавиатурные сокращения
        self.root.bind("<Control-o>", lambda e: self._open_file())
        self.root.bind("<Control-s>", lambda e: self._save_file())
        self.root.bind("<Control-z>", lambda e: self._undo())
        self.root.bind("<Control-y>", lambda e: self._redo())
        self.root.bind("<F5>", lambda e: self._process_full())
        self.root.bind("<F6>", lambda e: self._process_one_click_restore())

        # Событие изменения размера окна
        self.root.bind("<Configure>", self._on_resize)

    def _init_processor(self):
        """Инициализация процессора"""
        self._update_config()
        self.processor = ImageProcessor(self.config)

    def _update_config(self):
        """Обновление конфигурации из UI"""
        previous_use_gpu = self.config.use_gpu
        # Face restoration
        mode_map = {
            "hybrid_balanced": FaceRestorationMode.HYBRID_BALANCED,
            "hybrid_codeformer": FaceRestorationMode.HYBRID_CODEFORMER_BIAS,
            "hybrid_gfpgan": FaceRestorationMode.HYBRID_GFPGAN_BIAS,
            "codeformer": FaceRestorationMode.CODEFORMER_ONLY,
            "gfpgan": FaceRestorationMode.GFPGAN_ONLY,
        }
        self.config.face_restoration_mode = mode_map.get(
            self.face_mode_var.get(),
            FaceRestorationMode.HYBRID_BALANCED
        )
        self.config.face_restoration_strength = self.face_strength_slider.get()
        self.config.codeformer_fidelity = self.fidelity_slider.get()

        # Colorization
        self.config.colorization_mode = ColorizationMode.DDCOLOR if \
            self.color_mode_var.get() == "ddcolor" else ColorizationMode.DEOLDIFY
        self.config.colorization_strength = self.color_strength_slider.get()
        self.config.saturation_boost = self.saturation_slider.get()

        # Super Resolution
        self.config.sr_enabled = self.sr_enabled_var.get()
        self.config.sr_scale = self.sr_scale_var.get()

        # Defect removal
        self.config.scratch_removal_strength = self.scratch_slider.get()
        self.config.denoise_strength = self.denoise_slider.get()
        self.config.heavy_damage_restore = self.heavy_damage_var.get()
        self.config.halftone_moire_reduce = self.halftone_moire_var.get()

        # Post-processing
        self.config.sharpen_strength = self.sharpen_slider.get()
        self.config.contrast_enhance = self.contrast_slider.get()

        # Performance
        self.config.use_gpu = self.gpu_var.get()
        self.config.archival_max_quality = self.archival_max_var.get()
        self.config.auto_vision_touchup = self.auto_vision_var.get()

        # ImageProcessor components retain their own ONNX session references.
        # Recreate them when CPU/GPU selection changes so every component asks
        # ModelManager for a session bound to the selected provider.
        if self.processor is not None and previous_use_gpu != self.config.use_gpu:
            self.processor = ImageProcessor(self.config)

    # === Обработчики файлов ===

    def _download_models_clicked(self) -> None:
        """Скачивание ONNX-моделей с Hugging Face в папку models рядом с программой."""
        if download_models_bundle is None or estimate_total_bytes is None:
            messagebox.showerror(
                "Ошибка",
                "Модуль загрузки не найден. Запускайте из папки проекта или переустановите сборку.",
            )
            return
        if self.state.is_processing:
            messagebox.showinfo(
                "Занято",
                "Дождитесь окончания текущей обработки или загрузки.",
            )
            return

        try:
            approx = estimate_total_bytes()
        except Exception:
            approx = 0
        gb = approx / (1024 ** 3) if approx > 0 else 2.3

        if not messagebox.askokcancel(
            "Загрузка нейросетей",
            f"Будет загружено примерно {gb:.1f} ГБ в папку models рядом с программой.\n\n"
            "Нужен стабильный интернет. Уже скачанные файлы будут перезаписаны.\n\n"
            "Продолжить?",
            icon="warning",
        ):
            return

        cancel_event = threading.Event()

        def worker() -> None:
            def overall_progress(
                title: str, fi: int, n: int, cur: int, tot: int
            ) -> None:
                nn = max(n, 1)
                base = (fi - 1) / nn * 100.0
                add = (cur / tot * (100.0 / nn)) if tot > 0 else 0.0
                pct = int(min(99, base + add))
                msg = f"{fi}/{nn} — {title}"
                self.root.after(0, lambda p=pct, m=msg: self._set_progress(p, m))

            ok, msg = download_models_bundle(
                models_root=get_models_install_root(),
                cancel_event=cancel_event,
                overall_progress=overall_progress,
            )

            def finish() -> None:
                self.state.is_processing = False
                try:
                    self.download_models_btn.configure(state="normal")
                except Exception:
                    pass
                self._set_progress(100, "Готов")
                if ok:
                    ModelManager().reload_paths()
                    self._init_processor()
                    messagebox.showinfo(
                        "Загрузка завершена",
                        msg + "\n\nМожно открыть фото и нажать "
                        "«Восстановить автоматически».",
                    )
                else:
                    messagebox.showerror("Ошибка загрузки", msg)

            self.root.after(0, finish)

        self.state.is_processing = True
        try:
            self.download_models_btn.configure(state="disabled")
        except Exception:
            pass
        self._set_progress(0, "Подготовка к загрузке…")
        threading.Thread(target=worker, daemon=True).start()

    def _open_file(self):
        """Открыть файл изображения"""
        filetypes = [
            ("Изображения", "*.jpg *.jpeg *.png *.bmp *.tiff *.webp"),
            ("JPEG", "*.jpg *.jpeg"),
            ("PNG", "*.png"),
            ("Все файлы", "*.*"),
        ]

        path = filedialog.askopenfilename(filetypes=filetypes)

        if path:
            image = ImageUtils.load_image(path)
            if image is not None:
                self.state.original_image = image
                self.state.current_image = image.copy()
                self.state.processing_history = [image.copy()]
                self.state.history_index = 0

                try:
                    self._last_analysis_report = PhotoAutoAnalyzer.analyze(image)
                except Exception as exc:
                    logger.warning("Автооценка при открытии: %s", exc)
                    self._last_analysis_report = None

                self._update_display()
                self._update_info()
            else:
                messagebox.showerror("Ошибка", f"Не удалось загрузить: {path}")

    def _save_file(self):
        """Сохранить результат"""
        if self.state.current_image is None:
            messagebox.showwarning("Предупреждение", "Нет изображения для сохранения")
            return

        filetypes = [
            ("JPEG", "*.jpg"),
            ("PNG", "*.png"),
            ("TIFF", "*.tiff"),
            ("Все файлы", "*.*"),
        ]

        path = filedialog.asksaveasfilename(
            filetypes=filetypes,
            defaultextension=".jpg"
        )

        if path:
            if ImageUtils.save_image(self.state.current_image, path):
                messagebox.showinfo("Сохранение", f"Сохранено: {path}")
            else:
                messagebox.showerror("Ошибка", "Не удалось сохранить файл")

    # === Обработка изображений ===

    def _sync_ui_from_config(self) -> None:
        """Синхронизация слайдеров с текущим ProcessingConfig (после автопрофиля)."""
        face_to_ui = {
            FaceRestorationMode.HYBRID_BALANCED: "hybrid_balanced",
            FaceRestorationMode.HYBRID_CODEFORMER_BIAS: "hybrid_codeformer",
            FaceRestorationMode.HYBRID_GFPGAN_BIAS: "hybrid_gfpgan",
            FaceRestorationMode.CODEFORMER_ONLY: "codeformer",
            FaceRestorationMode.GFPGAN_ONLY: "gfpgan",
        }
        self.face_mode_var.set(
            face_to_ui.get(self.config.face_restoration_mode, "hybrid_balanced")
        )
        self.face_strength_slider.set(self.config.face_restoration_strength)
        self.fidelity_slider.set(self.config.codeformer_fidelity)
        col = (
            "ddcolor"
            if self.config.colorization_mode == ColorizationMode.DDCOLOR
            else "deoldify"
        )
        self.color_mode_var.set(col)
        self.color_strength_slider.set(self.config.colorization_strength)
        self.saturation_slider.set(self.config.saturation_boost)
        self.sr_enabled_var.set(self.config.sr_enabled)
        self.sr_scale_var.set(int(self.config.sr_scale))
        self.scratch_slider.set(self.config.scratch_removal_strength)
        self.denoise_slider.set(self.config.denoise_strength)
        self.heavy_damage_var.set(self.config.heavy_damage_restore)
        self.halftone_moire_var.set(self.config.halftone_moire_reduce)
        self.sharpen_slider.set(self.config.sharpen_strength)
        self.contrast_slider.set(self.config.contrast_enhance)
        self.gpu_var.set(self.config.use_gpu)
        self.archival_max_var.set(self.config.archival_max_quality)
        self.auto_vision_var.set(self.config.auto_vision_touchup)

    def _apply_analysis_after_process(
        self, rep: Optional[PhotoAnalysisReport]
    ) -> None:
        """Обновить текст автооценки после конвейера (на основе входного кадра)."""
        self._last_analysis_report = rep
        self._update_display()
        self._update_info()

    def _show_welcome_for_dad(self) -> None:
        """Приветствие при запуске."""
        win = ctk.CTkToplevel(self.root)
        win.title("")
        win.resizable(False, False)
        win.transient(self.root)
        try:
            win.attributes("-topmost", True)
        except Exception:
            pass

        mw, mh = 460, 360
        win.update_idletasks()
        rx = self.root.winfo_x() + max(0, (self.root.winfo_width() - mw) // 2)
        ry = self.root.winfo_y() + max(0, (self.root.winfo_height() - mh) // 2)
        win.geometry(f"{mw}x{mh}+{rx}+{ry}")

        ctk.CTkLabel(
            win,
            text="Папе с любовью от Владимира",
            font=("", 20, "bold"),
        ).pack(pady=(22, 10))

        hint = (
            "Кратко, как пользоваться:\n\n"
            "1. «Файл» → «Открыть» (или Ctrl+O) — выбрать фотографию.\n"
            "2. При первом запуске: «Скачать нейросети» — один раз, нужен интернет.\n"
            "3. Нажать по центру «Восстановить автоматически» (или F6) — программа "
            "сама оценит снимок и запустит восстановление.\n"
            "4. «Файл» → «Сохранить» (Ctrl+S) — сохранить результат.\n\n"
            "Ручная кисть и лассо отключены: всё делается автоматически."
        )
        ctk.CTkLabel(
            win,
            text=hint,
            wraplength=420,
            justify="left",
        ).pack(padx=18, pady=6)

        def _close() -> None:
            try:
                win.attributes("-topmost", False)
            except Exception:
                pass
            win.destroy()

        ctk.CTkButton(win, text="Понятно, спасибо", command=_close, width=200).pack(
            pady=(14, 18)
        )
        win.grab_set()
        win.focus_force()

    def _process_one_click_restore(self):
        """
        Режим для пользователя «открыл фото → одна кнопка → максимум из программы»:
        выставляет проверенный профиль и запускает полный конвейер.
        """
        if self.state.current_image is None:
            messagebox.showwarning(
                "Предупреждение",
                "Сначала откройте фотографию: меню «Файл» → «Открыть» или Ctrl+O",
            )
            return
        if self.state.is_processing:
            return

        self._update_config()
        self.config.apply_one_click_profile(
            use_gpu=self.gpu_var.get(),
            image=self.state.current_image,
        )
        try:
            rep_pre = PhotoAutoAnalyzer.analyze(self.state.current_image)
        except Exception as exc:
            logger.warning("Автооценка перед конвейером: %s", exc)
            rep_pre = None
        if rep_pre is not None:
            PhotoAutoAnalyzer.refine_config(self.config, rep_pre)
        self._sync_ui_from_config()
        self._last_analysis_report = rep_pre
        self._update_info()

        def process_thread():
            try:
                self.state.is_processing = True
                self.root.after(
                    0, lambda: self._set_progress(0, "Автовосстановление...")
                )

                result = self.processor.process(
                    self.state.current_image,
                    self._progress_callback,
                )
                rep_done = self.processor.last_analysis_report

                self.state.current_image = result
                self._add_to_history(result)

                self.root.after(
                    0,
                    lambda r=rep_done: self._apply_analysis_after_process(r),
                )
                self.root.after(0, lambda: self._set_progress(100, "Готово"))

            except Exception as e:
                logger.error(f"Ошибка обработки: {e}")
                self.root.after(0, lambda: messagebox.showerror("Ошибка", str(e)))
            finally:
                self.state.is_processing = False

        threading.Thread(target=process_thread, daemon=True).start()

    def _process_full(self):
        """Полная обработка"""
        if self.state.current_image is None:
            messagebox.showwarning("Предупреждение", "Сначала откройте изображение")
            return

        self._update_config()

        def process_thread():
            try:
                self.state.is_processing = True
                self._set_progress(0, "Инициализация...")

                result = self.processor.process(
                    self.state.current_image,
                    self._progress_callback
                )
                rep_done = self.processor.last_analysis_report

                self.state.current_image = result
                self._add_to_history(result)

                self.root.after(
                    0,
                    lambda r=rep_done: self._apply_analysis_after_process(r),
                )
                self.root.after(0, lambda: self._set_progress(100, "Готов"))

            except Exception as e:
                logger.error(f"Ошибка обработки: {e}")
                self.root.after(0, lambda: messagebox.showerror("Ошибка", str(e)))
            finally:
                self.state.is_processing = False

        threading.Thread(target=process_thread, daemon=True).start()

    def _process_faces_only(self):
        """Обработка только лиц"""
        if self.state.current_image is None:
            return

        self._update_config()

        def process():
            try:
                self.state.is_processing = True
                self._set_progress(0, "Детекция лиц...")

                faces = self.processor.face_detector.detect(self.state.current_image)
                self.state.faces = faces

                if not faces:
                    self.root.after(0, lambda: messagebox.showinfo(
                        "Информация",
                        "Лица не найдены"
                    ))
                    return

                self._set_progress(30, f"Найдено лиц: {len(faces)}")

                result = self.processor._restore_faces(self.state.current_image)

                self.state.current_image = result
                self._add_to_history(result)

                self.root.after(0, self._update_display)
                self.root.after(0, lambda: self._set_progress(100, "Готов"))

            except Exception as e:
                logger.error(f"Ошибка: {e}")
            finally:
                self.state.is_processing = False

        threading.Thread(target=process, daemon=True).start()

    def _process_colorize_only(self):
        """Только колоризация"""
        if self.state.current_image is None:
            return

        self._update_config()

        def process():
            try:
                self.state.is_processing = True
                self._set_progress(0, "Колоризация...")

                result = self.processor._colorize(self.state.current_image)

                self.state.current_image = result
                self._add_to_history(result)

                self.root.after(0, self._update_display)
                self.root.after(0, lambda: self._set_progress(100, "Готов"))

            except Exception as e:
                logger.error(f"Ошибка: {e}")
            finally:
                self.state.is_processing = False

        threading.Thread(target=process, daemon=True).start()

    def _process_sr_only(self):
        """Только Super Resolution"""
        if self.state.current_image is None:
            return

        self._update_config()

        def process():
            try:
                self.state.is_processing = True
                self._set_progress(0, "Super Resolution...")

                result = self.processor._super_resolution(self.state.current_image)

                self.state.current_image = result
                self._add_to_history(result)

                self.root.after(0, self._update_display)
                self.root.after(0, lambda: self._set_progress(100, "Готов"))

            except Exception as e:
                logger.error(f"Ошибка: {e}")
            finally:
                self.state.is_processing = False

        threading.Thread(target=process, daemon=True).start()

    # === Отображение ===

    def _update_display(self):
        """Обновить отображение"""
        if self.state.current_image is not None:
            self._display_image(self.state.current_image)

    def _display_image(self, image: np.ndarray):
        """Отобразить изображение на холсте"""
        # Масштабирование
        h, w = image.shape[:2]
        scale = self.state.zoom_level

        new_w = int(w * scale)
        new_h = int(h * scale)

        # Resize для отображения
        if scale != 1.0:
            display = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            display = image

        # Конвертация для Tkinter
        pil_image = Image.fromarray(display)
        self.photo_image = ImageTk.PhotoImage(pil_image)

        # Обновление холста
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo_image)
        self.canvas.configure(scrollregion=(0, 0, new_w, new_h))

        # Обновление метки масштаба
        self.zoom_label.configure(text=f"{int(scale * 100)}%")

    def _update_info(self):
        """Обновить информацию об изображении"""
        if self.state.current_image is not None:
            h, w = self.state.current_image.shape[:2]
            info = f"Размер: {w} x {h}\n"
            info += f"Масштаб: {int(self.state.zoom_level * 100)}%"
            rep = self._last_analysis_report
            if rep is not None and rep.summary_lines:
                info += "\n\n" + "\n".join(rep.summary_lines[:5])
                if len(rep.summary_lines) > 5:
                    info += "\n• …"
            self.info_label.configure(text=info)

    # === Масштабирование ===

    def _zoom_in(self):
        """Увеличить масштаб"""
        self.state.zoom_level = min(self.state.zoom_level * 1.25, 5.0)
        self._update_display()
        self._update_info()

    def _zoom_out(self):
        """Уменьшить масштаб"""
        self.state.zoom_level = max(self.state.zoom_level / 1.25, 0.1)
        self._update_display()
        self._update_info()

    def _zoom_fit(self):
        """По размеру окна"""
        if self.state.current_image is None:
            return

        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()

        img_h, img_w = self.state.current_image.shape[:2]

        scale_w = canvas_w / img_w
        scale_h = canvas_h / img_h

        self.state.zoom_level = min(scale_w, scale_h, 1.0)
        self._update_display()
        self._update_info()

    # === История ===

    def _add_to_history(self, image: np.ndarray):
        """Добавить в историю"""
        # Удаляем элементы после текущей позиции
        if self.state.history_index < len(self.state.processing_history) - 1:
            self.state.processing_history = \
                self.state.processing_history[:self.state.history_index + 1]

        self.state.processing_history.append(image.copy())
        self.state.history_index = len(self.state.processing_history) - 1

        # Ограничиваем размер истории
        max_history = 50
        if len(self.state.processing_history) > max_history:
            self.state.processing_history = \
                self.state.processing_history[-max_history:]
            self.state.history_index = len(self.state.processing_history) - 1

    def _undo(self):
        """Отменить"""
        if self.state.history_index > 0:
            self.state.history_index -= 1
            self.state.current_image = \
                self.state.processing_history[self.state.history_index].copy()
            self._update_display()

    def _redo(self):
        """Повторить"""
        if self.state.history_index < len(self.state.processing_history) - 1:
            self.state.history_index += 1
            self.state.current_image = \
                self.state.processing_history[self.state.history_index].copy()
            self._update_display()

    def _reset_image(self):
        """Сбросить к оригиналу"""
        if self.state.original_image is not None:
            self.state.current_image = self.state.original_image.copy()
            self._add_to_history(self.state.current_image)
            self._update_display()

    # === Вспомогательные ===

    def _on_resize(self, event):
        """Обработка изменения размера"""
        pass

    def _progress_callback(self, percent: int, message: str):
        """Callback для прогресса"""
        self.root.after(0, lambda: self._set_progress(percent, message))

    def _set_progress(self, percent: int, message: str):
        """Установить прогресс"""
        self.progress_bar.set(percent / 100)
        self.progress_label.configure(text=message)

    def _show_about(self):
        """Показать информацию о программе"""
        about_text = """
LebedevZai Heritage Restore v10.0

Профессиональное приложение для
восстановления старых фотографий.

Возможности:
• Гибридное восстановление лиц (GFPGAN + CodeFormer)
• Нейросетевая колоризация (DDColor / DeOldify)
• Super Resolution (Real-ESRGAN)
• Удаление дефектов и царапин
• Автооценка снимка (OpenCV) и точечная ретушь до конвейера
• Скачивание нейросетей из интернета (меню «Файл» или кнопка слева)

Авторы: LebedevZai Team
Лицензия: MIT
        """

        messagebox.showinfo("О программе", about_text)

    def run(self):
        """Запуск приложения"""
        self.root.mainloop()


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    """Точка входа"""
    print("=" * 60)
    print("LebedevZai Heritage Restore v10.0")
    print("=" * 60)
    print()
    print("Инициализация...")

    # Проверка зависимостей
    required_modules = [
        'cv2', 'numpy', 'PIL', 'customtkinter', 'onnxruntime'
    ]

    missing = []
    for module in required_modules:
        try:
            __import__(module)
        except ImportError:
            missing.append(module)

    if missing:
        print(f"\nОтсутствуют модули: {', '.join(missing)}")
        print("Установите их: pip install -r requirements.txt")
        sys.exit(1)

    print("Все зависимости установлены.")
    print("Запуск GUI...")

    # Запуск приложения
    app = HeritageRestoreApp()
    app.run()


if __name__ == "__main__":
    main()
