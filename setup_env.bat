@echo off
REM ===================================================================
REM  Setup lingkungan Python untuk EEG-Sempro (Windows)
REM
REM  Jalankan dengan cara PALING MUDAH:
REM    klik dua kali berkas ini
REM
REM  Atau dari Command Prompt:
REM    setup_env.bat
REM ===================================================================

setlocal

echo ===================================================================
echo  SETUP LINGKUNGAN - EEG-Sempro
echo ===================================================================
echo.

REM --- 1. pastikan dijalankan di folder yang benar --------------------
if not exist "requirements.txt" (
    echo [GAGAL] Berkas requirements.txt tidak ditemukan.
    echo.
    echo Anda menjalankan skrip ini di folder yang salah.
    echo Pindahkan setup_env.bat ke folder EEG-Sempro ^(yang berisi
    echo README.md, app.py, run_all.py^), lalu jalankan lagi.
    echo.
    pause
    exit /b 1
)
if not exist "src" (
    echo [GAGAL] Folder src tidak ditemukan. Anda berada di folder yang salah.
    pause
    exit /b 1
)
echo [OK] Berada di folder proyek yang benar.
echo.

REM --- 2. cari Python ------------------------------------------------
echo Mencari Python...
set "PY="

REM coba perintah "python" dulu
python --version >nul 2>&1
if not errorlevel 1 (
    set "PY=python"
    goto :punya_python
)

REM coba "py" (Python Launcher bawaan Windows)
py --version >nul 2>&1
if not errorlevel 1 (
    set "PY=py"
    goto :punya_python
)

echo [GAGAL] Python tidak ditemukan di komputer ini.
echo.
echo Cara memperbaiki:
echo   1. Buka https://www.python.org/downloads/ di browser
echo   2. Unduh "Python 3.11" atau lebih baru ^(64-bit^)
echo   3. JALANKAN installer, dan PENTING:
echo      centang "Add python.exe to PATH" di layar pertama
echo   4. Tutup jendela ini, buka lagi, jalankan setup_env.bat
echo.
pause
exit /b 1

:punya_python
for /f "delims=" %%v in ('%PY% --version 2^>^&1') do set "PYVER=%%v"
echo [OK] Ditemukan: %PYVER%  ^(perintah: %PY%^)
echo.

REM --- 3. buat venv --------------------------------------------------
if exist ".venv\Scripts\python.exe" (
    echo [LEWATI] Folder .venv sudah ada dan berisi Python.
    echo           Tidak dibuat ulang.
) else (
    echo Membuat lingkungan virtual di folder .venv ...
    %PY% -m venv .venv
    if errorlevel 1 (
        echo.
        echo [GAGAL] Gagal membuat .venv.
        echo Kemungkinan: paket venv tidak terpasang ^(umum pada Linux^), atau
        echo folder dilindungi. Coba jalankan Command Prompt sebagai Administrator.
        echo.
        pause
        exit /b 1
    )
    echo [OK] .venv dibuat.
)
echo.

REM --- 4. pakai python dari venv -------------------------------------
if not exist ".venv\Scripts\python.exe" (
    echo [GAGAL] .venv\Scripts\python.exe tidak ditemukan setelah pembuatan.
    pause
    exit /b 1
)
set "VPY=.venv\Scripts\python.exe"

REM --- 5. perbarui pip ----------------------------------------------
echo Memperbarui pip ...
"%VPY%" -m pip install --upgrade pip --quiet
echo [OK] pip diperbarui.
echo.

REM --- 6. pasang torch versi CPU lebih dulu (hemat ~4 GB) ------------
echo ===================================================================
echo  Memasang PyTorch ^(versi CPU - hemat ~4 GB^)
echo ===================================================================
echo.
echo Versi bawaan PyPI menyertakan paket CUDA ~4 GB yang tidak terpakai
echo bila komputer Anda tidak punya GPU NVIDIA. Kita coba versi CPU dulu.
echo.
"%VPY%" -m pip install torch --index-url https://download.pytorch.org/whl/cpu --quiet
if errorlevel 1 (
    echo.
    echo [LEWATI] Tidak bisa mengambil versi CPU ^(server PyTorch diblokir?^).
    echo          Versi biasa akan dipasang pada langkah berikutnya.
    echo          Ukurannya lebih besar ^(~6 GB^), tetapi tetap berfungsi.
) else (
    echo [OK] PyTorch versi CPU terpasang ^(jauh lebih kecil^).
)
echo.

REM --- 7. pasang dependensi lain --------------------------------------
echo ===================================================================
echo  Memasang dependensi dari requirements.txt
echo  Ini bisa memakan waktu 5-15 menit.
echo  JANGAN tutup jendela ini.
echo ===================================================================
echo.
"%VPY%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo [GAGAL] Sebagian dependensi gagal dipasang.
    echo Coba lagi sekali: jalankan setup_env.bat lagi.
    echo Bila tetap gagal, periksa koneksi internet.
    echo.
    pause
    exit /b 1
)
echo.
echo [OK] Semua dependensi terpasang.
echo.

REM --- 8. verifikasi -------------------------------------------------
echo ===================================================================
echo  VERIFIKASI
echo ===================================================================
"%VPY%" -c "import numpy, scipy, sklearn, torch, mne; print('  numpy   :', numpy.__version__); print('  scipy   :', scipy.__version__); print('  sklearn :', sklearn.__version__); print('  torch   :', torch.__version__); print('  mne     :', mne.__version__)"
if errorlevel 1 (
    echo.
    echo [AWAS] Verifikasi gagal - ada paket yang tidak bisa diimpor.
    echo Coba jalankan setup_env.bat lagi.
    echo.
    pause
    exit /b 1
)

echo.
echo ===================================================================
echo  SELESAI - LINGKUNGAN SIAP
echo ===================================================================
echo.
echo  Setiap kali Anda membuka Command Prompt baru, aktifkan dulu:
echo.
echo      .venv\Scripts\activate
echo.
echo  Setelah aktif, baris perintah akan diawali (.venv).
echo  Lalu Anda bisa menjalankan misalnya:
echo.
echo      python -m scripts.download_dataset --subset test
echo.
echo ===================================================================
echo.
pause
