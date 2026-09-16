"""Image preprocessing preserved from the experiment implementation."""
from pathlib import Path
import numpy as np
import tifffile as tiff
import torch
from PIL import Image
IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)

def to_hwc(arr):
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[..., None]
    if arr.ndim == 3 and arr.shape[0] <= 8 and arr.shape[-1] > 8:
        arr = np.moveaxis(arr, 0, -1)
    return arr


def load_rgb_tif(path):
    path = Path(path)
    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
        return Image.open(path).convert("RGB")
    arr = to_hwc(tiff.imread(path)).astype(np.float32)
    if arr.shape[-1] < 3:
        arr = np.repeat(arr[..., :1], 3, axis=-1)
    arr = arr[..., :3]
    out = np.zeros_like(arr, dtype=np.uint8)
    for c in range(3):
        x = arr[..., c]
        finite = np.isfinite(x)
        if finite.any():
            lo, hi = np.percentile(x[finite], [2, 98])
        else:
            lo, hi = 0.0, 1.0
        if hi <= lo:
            hi = lo + 1.0
        out[..., c] = np.clip((x - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def image_tensor(image):
    image = image.convert("RGB")
    w, h = image.size
    storage = torch.ByteStorage.from_buffer(image.tobytes())
    x = torch.ByteTensor(storage).view(h, w, 3).permute(2, 0, 1).float().div(255.0)
    mean = torch.tensor(IMAGENET_DEFAULT_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_DEFAULT_STD, dtype=torch.float32).view(3, 1, 1)
    return (x - mean) / std


def load_score(path, size):
    im = Image.open(path).convert("L").resize((size, size), Image.BILINEAR)
    return np.asarray(im).astype(np.float32) / 255.0
