@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
REM ===================================================================
REM  Ambil kode terbaru EEG-Sempro (Windows)
REM
REM  Jalankan dari mana saja -- skrip ini pindah sendiri ke folder proyek.
REM
REM  Skrip ini:
REM    1. Mendeteksi apakah folder ini repo git atau hasil ekstrak ZIP
REM    2. Bila repo git  -> git pull
REM    3. Bila bukan      -> memasang git repo (sekali saja), tanpa
REM                          menghapus data\raw\, data\*.npz, atau .venv\
REM
REM  Data mentah BDF, dataset .npz, hasil, dan .venv TIDAK dihapus.
REM ===================================================================

cd /d "%~dp0"

echo ===================================================================
echo  EEG-Sempro - Ambil Kode Terbaru
echo ===================================================================
echo.
echo Folder proyek : %CD%
echo.

REM --- pastikan ini memang folder proyek ------------------------------
if not exist "src" (
    echo [GAGAL] Folder "src" tidak ditemukan.
    echo.
    echo Letakkan update.bat di dalam folder EEG-Sempro, lalu jalankan lagi.
    echo Folder yang benar berisi: src\, scripts\, app.py, run_all.py
    echo.
    pause
    exit /b 1
)

REM --- apakah git tersedia? -------------------------------------------
where git >nul 2>&1
if errorlevel 1 (
    echo [INFO] Git belum terpasang di komputer ini.
    echo.
    echo Ada dua pilihan:
    echo.
    echo   A. Tanpa Git ^(paling mudah^):
    echo      1. Buka https://github.com/BoyLelah/EEG-Sempro
    echo      2. Tombol hijau "Code" ^-^> "Download ZIP"
    echo      3. Ekstrak, lalu SALIN folder data\raw dan file .npz
    echo         dari folder lama ke folder baru
    echo.
    echo   B. Pasang Git dulu: https://git-scm.com/download/win
    echo      ^(Next terus^), tutup jendela ini, buka lagi, jalankan update.bat
    echo.
    pause
    exit /b 1
)

echo [OK] Git ditemukan.
echo.

REM --- sudah repo git? ------------------------------------------------
git rev-parse --git-dir >nul 2>&1
if errorlevel 1 goto :PASANG

echo [INFO] Folder ini sudah repo git. Menjalankan git pull...
echo.
git pull
if errorlevel 1 (
    echo.
    echo [PERINGATAN] git pull gagal. Mencoba memperbaiki remote...
    echo.
    git remote remove origin >nul 2>&1
    git remote add origin https://github.com/BoyLelah/EEG-Sempro.git
    git fetch origin main
    git reset --hard origin/main
    if errorlevel 1 (
        echo.
        echo [GAGAL] Tidak bisa mengambil kode terbaru.
        echo Periksa koneksi internet, lalu jalankan update.bat lagi.
        echo.
        pause
        exit /b 1
    )
)
goto :SELESAI

:PASANG
echo [INFO] Folder ini belum repo git -- kemungkinan hasil ekstrak ZIP.
echo        Memasang sekarang ^(sekali saja^)...
echo.
echo        File yang TIDAK akan dihapus:
echo          - data\raw\        ^(berkas BDF hasil unduhan^)
echo          - data\*.npz       ^(dataset^)
echo          - .venv\           ^(lingkungan Python^)
echo.

git init -q
git remote add origin https://github.com/BoyLelah/EEG-Sempro.git
git fetch origin main
if errorlevel 1 (
    echo [GAGAL] Tidak bisa menghubungi GitHub. Periksa koneksi internet.
    echo.
    pause
    exit /b 1
)
git reset --hard origin/main
if errorlevel 1 (
    echo.
    echo [GAGAL] Gagal memasang berkas.
    echo.
    pause
    exit /b 1
)
git branch -M main
git branch --set-upstream-to=origin/main main >nul 2>&1

:SELESAI
echo.
echo ===================================================================
echo  SELESAI - kode sudah versi terbaru
echo ===================================================================
echo.

REM --- verifikasi cepat -----------------------------------------------
set "KURANG="
if not exist "scripts\build_dataset.py"  set "KURANG=1"
if not exist "scripts\download_dataset.py" set "KURANG=1"
if not exist "src\data_loader.py"        set "KURANG=1"
if defined KURANG (
    echo [AWAS] Beberapa berkas belum ada. Jalankan update.bat lagi.
) else (
    echo [OK] Berkas utama lengkap.
)

if exist "data\raw\ds006780\participants.tsv" (
    echo [OK] Dataset mentah ds006780 ditemukan.
) else if exist "data\raw" (
    echo [INFO] data\raw ada tetapi belum lengkap.
    echo        Lengkapi unduhan dengan:
    echo        .venv\Scripts\python -m scripts.download_dataset --subset rest
) else (
    echo [INFO] data\raw belum ada -- unduh dengan:
    echo        .venv\Scripts\python -m scripts.download_dataset --subset rest
)

if exist ".venv\Scripts\python.exe" (
    echo [OK] Lingkungan Python .venv ditemukan.
) else (
    echo [INFO] .venv belum ada -- jalankan dulu: setup_env.bat
)

echo.
echo Langkah berikutnya:
echo   .venv\Scripts\python -m scripts.build_dataset --single data\raw\ds006780\sub-1501\eeg\sub-1501_task-Restingstate_run-01_eeg.bdf --audit
echo.
pause
endlocal
