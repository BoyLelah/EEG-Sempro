#!/usr/bin/env bash
# ===================================================================
#  Setup lingkungan Python untuk EEG-Sempro (macOS / Linux)
#
#  Cara pakai:
#     bash setup_env.sh
#
#  (Di macOS/Linux, folder .venv TIDAK ikut ter-upload ke GitHub, jadi
#   harus dibuat sendiri. Skrip ini melakukannya untuk Anda.)
# ===================================================================

set -u

echo "==================================================================="
echo " SETUP LINGKUNGAN - EEG-Sempro"
echo "==================================================================="
echo

# --- 1. pastikan di folder yang benar --------------------------------
if [ ! -f "requirements.txt" ] || [ ! -d "src" ]; then
    echo "[GAGAL] Anda tidak berada di folder proyek EEG-Sempro."
    echo "        Folder yang benar berisi: requirements.txt, src/, app.py"
    echo "        Pindahkan setup_env.sh ke folder itu, lalu jalankan lagi."
    exit 1
fi
echo "[OK] Berada di folder proyek yang benar."
echo

# --- 2. cari Python -------------------------------------------------
PY=""
for cand in python3.12 python3.11 python3.10 python3 python; do
    if command -v "$cand" >/dev/null 2>&1; then
        if "$cand" -c 'import sys; sys.exit(0 if sys.version_info>=(3,9) else 1)' 2>/dev/null; then
            PY="$cand"
            break
        fi
    fi
done

if [ -z "$PY" ]; then
    echo "[GAGAL] Python 3.9+ tidak ditemukan."
    echo
    echo "Cara memperbaiki:"
    echo "  macOS : brew install python@3.11"
    echo "  Ubuntu: sudo apt install python3 python3-venv python3-pip"
    exit 1
fi
echo "[OK] Ditemukan: $($PY --version 2>&1)  (perintah: $PY)"
echo

# --- 3. buat venv ---------------------------------------------------
if [ -x ".venv/bin/python" ]; then
    echo "[LEWATI] Folder .venv sudah ada. Tidak dibuat ulang."
else
    echo "Membuat lingkungan virtual di folder .venv ..."
    if ! "$PY" -m venv .venv; then
        echo
        echo "[GAGAL] Gagal membuat .venv."
        echo "Di Ubuntu/Debian, paket venv mungkin belum terpasang:"
        echo "    sudo apt install python3-venv"
        exit 1
    fi
    echo "[OK] .venv dibuat."
fi
echo

VPY=".venv/bin/python"
if [ ! -x "$VPY" ]; then
    echo "[GAGAL] $VPY tidak ditemukan setelah pembuatan."
    exit 1
fi

# --- 4. perbarui pip -------------------------------------------------
echo "Memperbarui pip ..."
"$VPY" -m pip install --upgrade pip --quiet
echo "[OK] pip diperbarui."
echo

# --- 5. pasang torch versi CPU lebih dulu (hemat ~4 GB) --------------
echo "==================================================================="
echo " Memasang PyTorch (versi CPU - hemat ~4 GB)"
echo "==================================================================="
echo
echo "Versi bawaan PyPI menyertakan paket CUDA ~4 GB yang tidak terpakai"
echo "bila komputer Anda tidak punya GPU NVIDIA. Kita coba versi CPU dulu."
echo
if "$VPY" -m pip install torch --index-url https://download.pytorch.org/whl/cpu --quiet; then
    echo "[OK] PyTorch versi CPU terpasang (jauh lebih kecil)."
else
    echo "[LEWATI] Tidak bisa mengambil versi CPU (server PyTorch diblokir?)."
    echo "         Versi biasa akan dipasang pada langkah berikutnya."
    echo "         Ukurannya lebih besar (~6 GB), tetapi tetap berfungsi."
fi
echo

# --- 6. pasang dependensi lain ---------------------------------------
echo "==================================================================="
echo " Memasang dependensi dari requirements.txt"
echo " Ini bisa memakan waktu 5-15 menit."
echo " JANGAN tutup jendela ini."
echo "==================================================================="
echo
if ! "$VPY" -m pip install -r requirements.txt; then
    echo
    echo "[GAGAL] Sebagian dependensi gagal dipasang. Coba jalankan lagi."
    echo "Bila muncul 'externally-managed-environment', Anda tidak berada"
    echo "di dalam venv. Skrip ini seharusnya sudah mengatasinya."
    exit 1
fi
echo
echo "[OK] Semua dependensi terpasang."
echo
echo "Ukuran folder .venv: $(du -sh .venv 2>/dev/null | cut -f1)"
echo

# --- 7. verifikasi ---------------------------------------------------
echo "==================================================================="
echo " VERIFIKASI"
echo "==================================================================="
if ! "$VPY" -c "import numpy, scipy, sklearn, torch, mne
print('  numpy   :', numpy.__version__)
print('  scipy   :', scipy.__version__)
print('  sklearn :', sklearn.__version__)
print('  torch   :', torch.__version__)
print('  mne     :', mne.__version__)"; then
    echo
    echo "[AWAS] Verifikasi gagal - ada paket yang tidak bisa diimpor."
    exit 1
fi

echo
echo "==================================================================="
echo " SELESAI - LINGKUNGAN SIAP"
echo "==================================================================="
echo
echo " Setiap kali membuka terminal baru, aktifkan dulu:"
echo
echo "     source .venv/bin/activate"
echo
echo " Setelah aktif, baris perintah akan diawali (.venv)."
echo " Lalu jalankan misalnya:"
echo
echo "     python -m scripts.download_dataset --subset test"
echo
