"""
Konversi 64 kanal bandpower menjadi citra topomap multi-frekuensi (2D).

Untuk setiap epoch dan setiap pita frekuensi:
    nilai bandpower 64 kanal -> interpolasi ke grid 2D (mis. 64x64)
    -> satu "kanal citra". 5 pita = citra 5 kanal (5, H, W).

Normalisasi: min-max per pita per epoch ke [0, 1] agar skala antar-pita
setara untuk CNN. Di luar lingkaran kepala nilainya 0.
"""

import numpy as np
from scipy.interpolate import RBFInterpolator, griddata

# Nama tampilan pita untuk figure
BAND_LABELS = {
    "delta": "Delta (0.5-4 Hz)",
    "theta": "Theta (4-8 Hz)",
    "alpha": "Alpha (8-13 Hz)",
    "beta": "Beta (13-30 Hz)",
    "low_gamma": "Low-Gamma (30-45 Hz)",
}


def _grid(size):
    lin = np.linspace(-1.0, 1.0, size)
    gx, gy = np.meshgrid(lin, lin)
    return gx, gy


def interpolate_band(values, coords, size=64, method="thin_plate_spline"):
    """Interpolasi nilai 1D per kanal ke grid 2D (size x size).

    values : (n_channels,)
    coords : (n_channels, 2)
    Return : (size, size), di luar lingkaran kepala = 0
    """
    gx, gy = _grid(size)
    if method == "thin_plate_spline":
        rbf = RBFInterpolator(coords, values, kernel="thin_plate_spline",
                              smoothing=0.1)
        img = rbf(np.stack([gx.ravel(), gy.ravel()], axis=1)).reshape(size, size)
    else:  # linear / cubic via griddata
        pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
        img = griddata(coords, values, pts, method=method).reshape(size, size)
        # isi lubang NaN dengan nearest agar tidak ada lubang hitam
        if np.isnan(img).any():
            nearest = griddata(coords, values, pts, method="nearest").reshape(size, size)
            img = np.where(np.isnan(img), nearest, img)

    # mask di luar kepala (radius > 1.02)
    mask = (gx ** 2 + gy ** 2) <= 1.02 ** 2
    img = np.where(mask, img, 0.0)

    # normalisasi min-max ke [0, 1] (hanya di dalam kepala)
    inside = img[mask]
    lo, hi = inside.min(), inside.max()
    if hi > lo:
        img = (img - lo) / (hi - lo)
        img = np.where(mask, img, 0.0)
    return img.astype(np.float32)


def make_topomap(bandpower_epoch, coords, size=64, method="thin_plate_spline"):
    """Satu epoch bandpower (n_channels, n_bands) -> citra (n_bands, size, size)."""
    n_bands = bandpower_epoch.shape[1]
    maps = [interpolate_band(bandpower_epoch[:, b], coords, size, method)
            for b in range(n_bands)]
    return np.stack(maps, axis=0)


def topomap_dataset(log_bandpower, coords, size=64, method="thin_plate_spline"):
    """Seluruh dataset (N, n_ch, n_bands) -> (N, n_bands, size, size)."""
    out = np.empty((log_bandpower.shape[0], log_bandpower.shape[2], size, size),
                   dtype=np.float32)
    for i in range(log_bandpower.shape[0]):
        out[i] = make_topomap(log_bandpower[i], coords, size, method)
        if (i + 1) % 200 == 0:
            print(f"  topomap {i + 1}/{log_bandpower.shape[0]} epoch...")
    return out


def plot_topomap(topomap, band_names, title="", cmap="viridis", save_path=None):
    """Visualisasi 5 pita berdampingan. topomap: (n_bands, H, W)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_bands = topomap.shape[0]
    fig, axes = plt.subplots(1, n_bands, figsize=(3 * n_bands, 3.2))
    if n_bands == 1:
        axes = [axes]
    for ax, b, name in zip(axes, range(n_bands), band_names):
        ax.imshow(topomap[b], cmap=cmap, vmin=0, vmax=1, origin="lower")
        ax.set_title(BAND_LABELS.get(name, name), fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return save_path
    return fig


def plot_topomap_with_cam(topomap, cam, band_names, title="", save_path=None,
                          cam_threshold=0.55, smooth_sigma=1.5):
    """Figure 2 baris: topomap polos (atas) + overlay Grad-CAM (bawah).

    Overlay hanya di area dengan nilai CAM >= cam_threshold supaya warna
    topomap asli tetap terlihat (bukan tertutup peta panas seluruh kepala).
    Band dengan skor tumpang-tindih tertinggi ditandai bintang.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from scipy.ndimage import gaussian_filter

    topomap = np.asarray(topomap)
    cam = np.asarray(cam, dtype=float)
    if smooth_sigma > 0:  # CAM berasal dari feature map 16x16 -> haluskan
        cam = gaussian_filter(cam, sigma=smooth_sigma)
        lo, hi = cam.min(), cam.max()
        cam = (cam - lo) / (hi - lo + 1e-8)
    n_bands = topomap.shape[0]
    # batasi overlay ke dalam lingkaran kepala (luar kepala = topomap 0)
    h, w = topomap.shape[1], topomap.shape[2]
    yy, xx = np.mgrid[0:h, 0:w]
    radius = np.sqrt(((xx - (w - 1) / 2) / (w / 2)) ** 2 +
                     ((yy - (h - 1) / 2) / (h / 2)) ** 2)
    inside_head = radius <= 1.0
    cam = np.where(inside_head, cam, 0.0)
    band_score = [(topomap[b] * cam).sum() for b in range(n_bands)]
    best = int(np.argmax(band_score))

    fig, axes = plt.subplots(2, n_bands, figsize=(3 * n_bands, 6.0),
                             squeeze=False)
    cam_masked = np.ma.masked_less(cam, cam_threshold)
    for b in range(n_bands):
        label = BAND_LABELS.get(band_names[b], band_names[b])
        if b == best:
            label += " ★"
        ax_top, ax_bot = axes[0, b], axes[1, b]
        ax_top.imshow(topomap[b], cmap="viridis", vmin=0, vmax=1,
                      origin="lower")
        ax_top.set_title(label, fontsize=10,
                         fontweight="bold" if b == best else "normal")
        ax_bot.imshow(topomap[b], cmap="viridis", vmin=0, vmax=1,
                      origin="lower")
        ax_bot.imshow(cam_masked, cmap="jet", alpha=0.6, origin="lower",
                      vmin=cam_threshold, vmax=1.0)
        for ax in (ax_top, ax_bot):
            ax.set_xticks([]); ax.set_yticks([])
    axes[0, 0].set_ylabel("Topomap", fontsize=10)
    axes[1, 0].set_ylabel("Grad-CAM", fontsize=10)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return save_path
    return fig
