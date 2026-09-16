import json
import math
import re
from pathlib import Path

import numpy as np
import tifffile as tiff
import torch
from PIL import Image
from torch.utils.data import Dataset


REQUIRED_IMAGE_FILES = ("I1.tif", "I2.tif")
IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)

FLAIR_CLASS_NAMES = [
    "building",
    "pervious surface",
    "impervious surface",
    "bare soil",
    "water",
    "coniferous",
    "deciduous",
    "brushwood",
    "vineyard",
    "herbaceous vegetation",
    "agricultural land",
    "plowed land",
    "swimming pool",
    "snow",
    "clear cut",
    "mixed",
    "ligneous",
    "greenhouse",
    "other",
]

FLAIR_HEX_COLORS = [
    "#db0e9a",
    "#938e7b",
    "#f80c00",
    "#a97101",
    "#1553ae",
    "#194a26",
    "#46e483",
    "#f3a60d",
    "#660082",
    "#55ff00",
    "#fff30d",
    "#e4df7c",
    "#3de6eb",
    "#ffffff",
    "#8ab3a0",
    "#6b714f",
    "#c5dc42",
    "#9999ff",
    "#000000",
]

FLAIR_ALIAS_TO_CLASS = {
    "building": "building",
    "house": "building",
    "houses": "building",
    "structure": "building",
    "structures": "building",
    "pervious surface": "pervious surface",
    "pervious": "pervious surface",
    "impervious surface": "impervious surface",
    "impervious": "impervious surface",
    "road": "impervious surface",
    "roads": "impervious surface",
    "pavement": "impervious surface",
    "asphalt": "impervious surface",
    "street": "impervious surface",
    "road/pavement/asphalt/street": "impervious surface",
    "bare soil": "bare soil",
    "bareland": "bare soil",
    "bare land": "bare soil",
    "soil": "bare soil",
    "water": "water",
    "coniferous": "coniferous",
    "coniferous forest": "coniferous",
    "coniferous trees": "coniferous",
    "deciduous": "deciduous",
    "deciduous forest": "deciduous",
    "deciduous trees": "deciduous",
    "brushwood": "brushwood",
    "shrubs": "brushwood",
    "shrub": "brushwood",
    "bushes": "brushwood",
    "shrubs/brushwood/bushes": "brushwood",
    "vineyard": "vineyard",
    "herbaceous vegetation": "herbaceous vegetation",
    "grass": "herbaceous vegetation",
    "grassland": "herbaceous vegetation",
    "vegetation/grass/meadow": "herbaceous vegetation",
    "meadow": "herbaceous vegetation",
    "agricultural land": "agricultural land",
    "agriculture": "agricultural land",
    "farmland": "agricultural land",
    "plowed land": "plowed land",
    "ploughed land": "plowed land",
    "swimming pool": "swimming pool",
    "swimming_pool": "swimming pool",
    "pool": "swimming pool",
    "snow": "snow",
    "clear cut": "clear cut",
    "clearcut": "clear cut",
    "mixed": "mixed",
    "mixed forest": "mixed",
    "forest": "mixed",
    "forest/trees/woodland": "mixed",
    "trees": "mixed",
    "tree": "mixed",
    "woodland": "mixed",
    "ligneous": "ligneous",
    "greenhouse": "greenhouse",
    "other": "other",
}


def _hex_to_rgb(hex_color):
    h = hex_color.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)]


FLAIR_PALETTE = np.array([[0, 0, 0]] + [_hex_to_rgb(c) for c in FLAIR_HEX_COLORS], dtype=np.uint8)


def canonicalize_flair_class(name):
    key = re.sub(r"\s+", " ", str(name).strip().lower().replace("_", " "))
    return FLAIR_ALIAS_TO_CLASS.get(key, FLAIR_ALIAS_TO_CLASS.get(str(name).strip().lower(), "other"))


def is_lfs_pointer(path):
    path = Path(path)
    if not path.is_file():
        return True
    with path.open("rb") as f:
        head = f.read(80)
    return head.startswith(b"version https://git-lfs.github.com/spec")


def sample_has_images(sample_dir):
    sample_dir = Path(sample_dir)
    return all((sample_dir / name).is_file() and not is_lfs_pointer(sample_dir / name)
               for name in REQUIRED_IMAGE_FILES)


def _to_hwc(arr):
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[..., None]
    if arr.ndim == 3 and arr.shape[0] <= 8 and arr.shape[-1] > 8:
        arr = np.moveaxis(arr, 0, -1)
    return arr


def load_rgb_tif(path):
    arr = _to_hwc(tiff.imread(path)).astype(np.float32)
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


def normalize_image_tensor(image):
    image = image.convert("RGB")
    width, height = image.size
    storage = torch.ByteStorage.from_buffer(image.tobytes())
    tensor = torch.ByteTensor(storage).view(height, width, 3).permute(2, 0, 1).float()
    tensor = tensor / 255.0
    mean = torch.tensor(IMAGENET_DEFAULT_MEAN, dtype=tensor.dtype).view(3, 1, 1)
    std = torch.tensor(IMAGENET_DEFAULT_STD, dtype=tensor.dtype).view(3, 1, 1)
    return (tensor - mean) / std


LOC_WORDS = {
    "left": ["left", "west"],
    "right": ["right", "east"],
    "top": ["top", "upper", "north"],
    "bottom": ["bottom", "lower", "south"],
    "center": ["center", "centre", "middle", "central"],
}


def parse_location_center(text):
    t = text.lower()
    has_loc = False
    cx, cy = 0.5, 0.5
    sx, sy = 0.55, 0.55

    if any(w in t for w in LOC_WORDS["left"]):
        cx, sx, has_loc = 0.18, 0.32, True
    if any(w in t for w in LOC_WORDS["right"]):
        cx, sx, has_loc = 0.82, 0.32, True
    if any(w in t for w in LOC_WORDS["top"]):
        cy, sy, has_loc = 0.18, 0.32, True
    if any(w in t for w in LOC_WORDS["bottom"]):
        cy, sy, has_loc = 0.82, 0.32, True
    if any(w in t for w in LOC_WORDS["center"]):
        cx, cy, sx, sy, has_loc = 0.5, 0.5, 0.35, 0.35, True

    horizontal = any(w in t for w in LOC_WORDS["left"] + LOC_WORDS["right"])
    vertical = any(w in t for w in LOC_WORDS["top"] + LOC_WORDS["bottom"])
    if horizontal and not vertical:
        cy, sy = 0.5, 0.8
    if vertical and not horizontal:
        cx, sx = 0.5, 0.8

    return has_loc, cx, cy, sx, sy


def build_location_maps(text, size):
    yy, xx = torch.meshgrid(
        torch.linspace(0, 1, size),
        torch.linspace(0, 1, size),
        indexing="ij",
    )
    has_loc, cx, cy, sx, sy = parse_location_center(text)
    if has_loc:
        prior = torch.exp(-(((xx - cx) ** 2) / (2 * sx ** 2) + ((yy - cy) ** 2) / (2 * sy ** 2)))
        prior = prior / prior.max().clamp_min(1e-6)
    else:
        prior = torch.ones_like(xx)
    return torch.stack([xx, yy, prior], dim=0).float()


def clean_text(text):
    return re.sub(r"\s+", " ", str(text).strip())


def read_optional_change_mask(path, size):
    path = Path(path)
    if not path.is_file() or is_lfs_pointer(path):
        return None
    mask = Image.open(path).convert("L").resize((size, size), Image.NEAREST)
    return (np.array(mask) > 0).astype(np.uint8)


def palette(n):
    base = FLAIR_PALETTE
    if n <= len(base):
        return base[:n]
    extra = []
    for i in range(n - len(base)):
        h = (i * 0.61803398875) % 1.0
        r = int(127 + 110 * math.sin(2 * math.pi * h))
        g = int(127 + 110 * math.sin(2 * math.pi * (h + 0.333)))
        b = int(127 + 110 * math.sin(2 * math.pi * (h + 0.666)))
        extra.append([max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b))])
    return np.concatenate([base, np.array(extra, dtype=np.uint8)], axis=0)


class TDBiWeakDataset(Dataset):
    def __init__(self, manifest, class_map, tokenizer, image_size=352, split=None, load_gt=False):
        self.items = json.loads(Path(manifest).read_text())
        if split is not None:
            self.items = [x for x in self.items if x.get("split") == split]
        self.class_map = json.loads(Path(class_map).read_text())
        self.class_to_id = self.class_map["class_to_id"]
        self.class_names = self.class_map["class_names"]
        self.tokenizer = tokenizer
        self.image_size = int(image_size)
        self.load_gt = bool(load_gt)

    def __len__(self):
        return len(self.items)

    def _load_img(self, path):
        im = load_rgb_tif(path).resize((self.image_size, self.image_size), Image.BICUBIC)
        return normalize_image_tensor(im)

    def __getitem__(self, idx):
        item = self.items[idx]
        source = clean_text(item["source"])
        target = clean_text(item["target"])
        instruction = clean_text(item["instruction"])
        source_id = int(self.class_to_id[source])
        target_id = int(self.class_to_id[target])

        out = {
            "i1": self._load_img(item["i1"]),
            "i2": self._load_img(item["i2"]),
            "tokens": self.tokenizer(instruction).long(),
            "loc": build_location_maps(instruction, self.image_size),
            "source_id": torch.tensor(source_id, dtype=torch.long),
            "target_id": torch.tensor(target_id, dtype=torch.long),
            "sample_dir": item["sample_dir"],
            "sample_id": f"{item['zone']}_{item['image_id']}",
            "zone": item["zone"],
            "image_id": item["image_id"],
            "instruction": instruction,
            "source": source,
            "target": target,
            "change_mask_path": item.get("change_mask", ""),
        }
        if self.load_gt:
            gt = read_optional_change_mask(item.get("change_mask", ""), self.image_size)
            if gt is None:
                gt = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
            out["gt_binary"] = torch.from_numpy(gt[None]).float()
        return out
