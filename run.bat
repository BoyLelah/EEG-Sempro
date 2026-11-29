@echo off
REM ===================================================================
REM  Penjalan perintah EEG-Sempro (Windows)
REM
REM  Keunggulan: Anda TIDAK perlu mengaktifkan .venv lebih dulu.
REM  Skrip ini memakai Python dari .venv secara langsung, jadi tidak
REM  mungkin salah path.
REM
REM  Contoh pakai:
REM      run.bat -m scripts.download_dataset --subset test
REM      run.bat -m scripts.check_dataset
REM      run.bat run_all.py
REM      run.bat -m pip install openneuro-py
REM
REM  Tanpa argumen: menampilkan bantuan dan memeriksa lingkungan.
REM ===================================================================

setlocal

REM --- pastikan di folder yang benar ---------------------------------
if not exist "src" (
    echo [GAGAL] Folder "src" tidak ditemukan.
    echo.
    echo Anda menjalankan run.bat di folder yang salah.
    echo Folder yang benar berisi: src\, scripts\, app.py, run_all.py
    echo.
    echo Sekarang Anda berada di: %CD%
    echo.
    pause
    exit /b 1
)

REM --- pastikan .venv sudah dibuat ------------------------------------
if not exist ".venv\Scripts\python.exe" (
    echo [GAGAL] Lingkungan Python belum dibuat.
    echo.
    echo Jalankan dulu:  setup_env.bat
    echo lalu ulangi perintah ini.
    echo.
    pause
    exit /b 1
)

set "VPY=.venv\Scripts\python.exe"

REM --- tanpa argumen: tampilkan bantuan ------------------------------
if "%~1"=="" (
    echo ===================================================================
    echo  EEG-Sempro - Penjalan Perintah
    echo ===================================================================
    echo.
    echo Python venv : %VPY%
    echo.
    "%VPY%" -c "import sys; print('Versi Python :', sys.version.split()[0])"
    "%VPY%" -c "import importlib.util as u; print('openneuro-py :', 'terpasang' if u.find_spec('openneuro') else 'BELUM - jalankan: run.bat -m pip install openneuro-py')" 2>nul
    "%VPY%" -c "import importlib.util as u; print('torch        :', 'terpasang' if u.find_spec('torch') else 'BELUM')" 2>nul
    "%VPY%" -c "import importlib.util as u; print('mne          :', 'terpasang' if u.find_spec('mne') else 'BELUM')" 2>nul
    echo.
    echo -------------------------------------------------------------------
    echo  Cara pakai
    echo -------------------------------------------------------------------
    echo.
    echo   run.bat -m scripts.download_dataset --subset test
    echo       Unduh 1 subjek untuk uji ^(perpustakaan dataset asli^)
    echo.
    echo   run.bat -m scripts.check_dataset
    echo       Periksa kesehatan dataset .npz
    echo.
    echo   run.bat run_all.py
    echo       Jalankan pipeline lengkap ^(30-35 menit^)
    echo.
    echo   run.bat -m pip install openneuro-py
    echo       Pasang paket tambahan ke dalam .venv
    echo.
    echo   run.bat -m streamlit run app.py
    echo       Jalankan aplikasi demo
    echo.
    echo ===================================================================
    echo.
    pause
    exit /b 0
)

REM --- jalankan perintah dengan Python dari venv ----------------------
"%VPY%" %*
set "KODE=%ERRORLEVEL%"

if not "%KODE%"=="0" (
    echo.
    echo [selesai dengan kode galat %KODE%]
    echo Salin-tempel pesan di atas bila butuh bantuan.
    echo.
)

endlocal & exit /b %KODE%
