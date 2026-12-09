@echo off
REM ============================================================
REM LebedevZai Heritage Restore v10.0 - Build Script
REM ============================================================
REM
REM Этот скрипт собирает приложение в исполняемый файл .exe
REM с использованием PyInstaller.
REM
REM Требования:
REM - Python 3.9+
REM - PyInstaller: pip install pyinstaller
REM - Все зависимости из requirements.txt
REM
REM Использование:
REM   build.bat          - Обычная сборка
REM   build.bat clean    - Очистка перед сборкой
REM   build.bat dev      - Режим разработки (с консолью)
REM
REM ============================================================

setlocal enabledelayedexpansion

REM Конфигурация
set APP_NAME=HeritageRestore
set APP_VERSION=10.0
set MAIN_SCRIPT=src\main.py
set DIST_DIR=dist
set BUILD_DIR=build
set ICON_FILE=assets\icon.ico

REM Цвета для вывода
set GREEN=[92m
set YELLOW=[93m
set RED=[91m
set RESET=[0m

echo.
echo ============================================================
echo   LebedevZai Heritage Restore v%APP_VERSION% - Build Script
echo ============================================================
echo.

REM Проверка параметров
set CLEAN_BUILD=0
set DEV_MODE=0
set ONE_FILE=1

:parse_args
if "%~1"=="" goto :end_parse
if /i "%~1"=="clean" set CLEAN_BUILD=1
if /i "%~1"=="dev" set DEV_MODE=1
if /i "%~1"=="dir" set ONE_FILE=0
shift
goto :parse_args
:end_parse

REM Очистка только генерируемых каталогов.
REM Не удаляйте *.spec: это исходные файлы конфигурации сборки.
if %CLEAN_BUILD%==1 (
    echo %YELLOW%Очистка предыдущей сборки...%RESET%
    if exist %BUILD_DIR% rmdir /s /q %BUILD_DIR%
    if exist %DIST_DIR% rmdir /s /q %DIST_DIR%
    echo %GREEN%Очистка завершена.%RESET%
    echo.
)

REM Проверка основного скрипта
if not exist "%MAIN_SCRIPT%" (
    echo %RED%Ошибка: не найден %MAIN_SCRIPT%.%RESET%
    exit /b 1
)

REM Проверка Python
echo %YELLOW%Проверка Python...%RESET%
python --version >nul 2>&1
if errorlevel 1 (
    echo %RED%Ошибка: Python не найден. Установите Python 3.9+%RESET%
    exit /b 1
)

REM Проверка PyInstaller
echo %YELLOW%Проверка PyInstaller...%RESET%
python -c "import PyInstaller" >nul 2>&1
if errorlevel 1 (
    echo %YELLOW%PyInstaller не найден. Установка...%RESET%
    python -m pip install pyinstaller
    if errorlevel 1 exit /b 1
)

REM Проверка основных зависимостей
echo %YELLOW%Проверка зависимостей...%RESET%
python -c "import cv2, numpy, PIL, customtkinter" >nul 2>&1
if errorlevel 1 (
    echo %YELLOW%Некоторые зависимости отсутствуют. Установка...%RESET%
    python -m pip install -r requirements.txt
    if errorlevel 1 exit /b 1
)

REM Создание директорий
if not exist "%BUILD_DIR%" mkdir "%BUILD_DIR%"
if not exist "%DIST_DIR%" mkdir "%DIST_DIR%"

REM Формирование аргументов PyInstaller
set PYINSTALL_ARGS=--name %APP_NAME%_v%APP_VERSION%
set PYINSTALL_ARGS=%PYINSTALL_ARGS% --distpath %DIST_DIR%
set PYINSTALL_ARGS=%PYINSTALL_ARGS% --workpath %BUILD_DIR%

REM Однофайловая сборка
if %ONE_FILE%==1 (
    set PYINSTALL_ARGS=%PYINSTALL_ARGS% --onefile
) else (
    set PYINSTALL_ARGS=%PYINSTALL_ARGS% --onedir
)

REM Режим разработки (с консолью)
if %DEV_MODE%==0 (
    set PYINSTALL_ARGS=%PYINSTALL_ARGS% --noconsole
    set PYINSTALL_ARGS=%PYINSTALL_ARGS% --windowed
)

REM Иконка если есть
if exist "%ICON_FILE%" (
    set PYINSTALL_ARGS=%PYINSTALL_ARGS% --icon "%ICON_FILE%"
)

REM Добавление данных
if exist models (
    set PYINSTALL_ARGS=%PYINSTALL_ARGS% --add-data "models;models"
)
if exist config (
    set PYINSTALL_ARGS=%PYINSTALL_ARGS% --add-data "config;config"
)
if exist assets (
    set PYINSTALL_ARGS=%PYINSTALL_ARGS% --add-data "assets;assets"
)

REM Скрытый импорт для ONNX Runtime
set PYINSTALL_ARGS=%PYINSTALL_ARGS% --hidden-import onnxruntime
set PYINSTALL_ARGS=%PYINSTALL_ARGS% --hidden-import onnxruntime.capi.onnxruntime_pybind11_state

REM Скрытый импорт для OpenCV
set PYINSTALL_ARGS=%PYINSTALL_ARGS% --hidden-import cv2
set PYINSTALL_ARGS=%PYINSTALL_ARGS% --hidden-import numpy

REM Скрытый импорт для PIL
set PYINSTALL_ARGS=%PYINSTALL_ARGS% --hidden-import PIL
set PYINSTALL_ARGS=%PYINSTALL_ARGS% --hidden-import PIL.Image

REM Скрытый импорт для CustomTkinter
set PYINSTALL_ARGS=%PYINSTALL_ARGS% --hidden-import customtkinter
set PYINSTALL_ARGS=%PYINSTALL_ARGS% --recursive-copy-metadata customtkinter

REM Основной скрипт
set PYINSTALL_ARGS=%PYINSTALL_ARGS% %MAIN_SCRIPT%

echo.
echo %YELLOW%Запуск PyInstaller...%RESET%
echo Аргументы: %PYINSTALL_ARGS%
echo.

python -m PyInstaller %PYINSTALL_ARGS%

if errorlevel 1 (
    echo.
    echo %RED%========================================%RESET%
    echo %RED%Ошибка сборки!%RESET%
    echo %RED%========================================%RESET%
    exit /b 1
)

echo.
echo %GREEN%========================================%RESET%
echo %GREEN%Сборка успешно завершена!%RESET%
echo %GREEN%========================================%RESET%
echo.
echo Исполняемый файл: %DIST_DIR%\%APP_NAME%_v%APP_VERSION%.exe
echo.

REM Создание дистрибутива
if %ONE_FILE%==0 (
    echo %YELLOW%Создание дистрибутива...%RESET%

    if exist models (
        xcopy /e /i /y models %DIST_DIR%\%APP_NAME%_v%APP_VERSION%\models >nul
    )
    if exist config (
        xcopy /e /i /y config %DIST_DIR%\%APP_NAME%_v%APP_VERSION%\config >nul
    )

    if exist "C:\Program Files\7-Zip\7z.exe" (
        "C:\Program Files\7-Zip\7z.exe" a -tzip %DIST_DIR%\%APP_NAME%_v%APP_VERSION%.zip %DIST_DIR%\%APP_NAME%_v%APP_VERSION%\ >nul
        echo %GREEN%Архив создан: %DIST_DIR%\%APP_NAME%_v%APP_VERSION%.zip%RESET%
    )
)

echo.
echo %GREEN%Готово!%RESET%

endlocal
