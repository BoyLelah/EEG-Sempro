"""
Grad-CAM untuk Lightweight CNN — penjelasan visual "di mana model melihat".

Menghasilkan peta aktivasi (H, W) yang menunjukkan area topomap yang paling
berpengaruh terhadap prediksi kelas target.
"""

import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def fwd_hook(module, inp, out):
            self.activations = out

        def bwd_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0]

        self.target_layer.register_forward_hook(fwd_hook)
        self.target_layer.register_full_backward_hook(bwd_hook)

    @torch.no_grad()
    def _forward_no_grad(self, x):
        self.model.eval()
        return self.model(x)

    def __call__(self, x, target_class=None):
        """x: tensor (1, C, H, W). Return: numpy (H, W) float 0..1."""
        self.model.eval()
        x = x.clone().detach().requires_grad_(True)
        out = self.model(x)
        if target_class is None:
            target_class = int(out.argmax(dim=1).item())
        loss = out[0, target_class]
        self.model.zero_grad()
        loss.backward()

        # bobot kanal = rata-rata gradien per kanal
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1,1,h,w)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear",
                            align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.astype(np.float32)


def overlay_cam(topomap_band, cam, alpha=0.5, cmap="jet"):
    """Overlay Grad-CAM di atas satu pita topomap. Return figure matplotlib."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(topomap_band, cmap="viridis", vmin=0, vmax=1, origin="lower")
    ax.imshow(cam, cmap=cmap, alpha=alpha, origin="lower")
    ax.set_title("Grad-CAM overlay")
    ax.set_xticks([]); ax.set_yticks([])
    return fig
