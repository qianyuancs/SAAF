"""Manifest loading and mask-free detector training data."""
import json
from pathlib import Path
import torch
from torch.utils.data import Dataset
from PIL import Image
from .preprocessing import image_tensor, load_rgb_tif, load_score


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sample_id(row):
    name = f"{row['zone']}_{row['image_id']}" if "zone" in row else str(row["image_id"])
    if not name or name in {".", ".."} or any(c in name for c in '/\\:\x00'):
        raise ValueError(f"Unsafe sample identifier: {name!r}")
    return name


def load_rows(manifest, split, data_root=None):
    obj = read_json(manifest)
    if isinstance(obj, list):
        rows = obj
    elif isinstance(obj, dict):
        rows = [row for value in obj.values() if isinstance(value, list) for row in value]
    else:
        raise ValueError("Manifest must be a list or a dictionary of lists")
    rows = [dict(row) for row in rows if split == "all" or row.get("split") == split]
    if not rows:
        raise ValueError(f"Manifest has no samples for split={split}")
    seen = set()
    base = Path(data_root).resolve() if data_root else Path(manifest).resolve().parent
    for row in rows:
        for key in ("image_id", "i1", "i2", "source", "target"):
            if key not in row:
                raise ValueError(f"Manifest row is missing {key}")
        name = sample_id(row)
        if name in seen:
            raise ValueError(f"Duplicate sample identifier: {name}")
        seen.add(name)
        for key in ("i1", "i2", "change_mask"):
            if row.get(key):
                path = Path(row[key])
                row[key] = str(path if path.is_absolute() else base/path)
    return rows


def validate_class_map(class_map):
    mapping = class_map["class_to_id"]
    values = [int(v) for v in mapping.values()]
    if len(values) != len(set(values)) or sorted(values) != list(range(1, len(values)+1)):
        raise ValueError("Expected unique foreground class IDs 1..N; background is ID 0")
    return len(values)+1


def pair_tensor(row, image_size):
    images = [load_rgb_tif(row[key]).resize((image_size, image_size), Image.BICUBIC) for key in ("i1", "i2")]
    x1, x2 = [image_tensor(image) for image in images]
    # Difference is computed AFTER ImageNet normalization, as in the original loader.
    return torch.cat([x1, x2, torch.abs(x2-x1)], dim=0)


class TrainingPairs(Dataset):
    """Reads image pairs, caption classes and teacher scores; never reads GT masks."""
    def __init__(self, manifest, class_map, pseudo_root, split, image_size=256, data_root=None):
        if split not in {"train", "val"}:
            raise ValueError("TrainingPairs supports train/val only")
        self.rows = load_rows(manifest, split, data_root)
        validate_class_map(class_map)
        self.class_to_id = class_map["class_to_id"]
        self.root = Path(pseudo_root)
        self.image_size = image_size
        for row in self.rows:
            for key in ("source", "target"):
                if row[key] not in self.class_to_id:
                    raise ValueError(f"Unknown {key} class: {row[key]}")
            for path in (Path(row["i1"]), Path(row["i2"]), self.root/sample_id(row)/"change_score.png"):
                if not path.is_file() or path.stat().st_size == 0:
                    raise FileNotFoundError(f"Missing/empty input; no samples will be silently dropped: {path}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        name = sample_id(row)
        score = load_score(self.root/name/"change_score.png", self.image_size)
        return {"image": pair_tensor(row, self.image_size),
                "source_id": torch.tensor(int(self.class_to_id[row["source"]]), dtype=torch.long),
                "target_id": torch.tensor(int(self.class_to_id[row["target"]]), dtype=torch.long),
                "score": torch.tensor(score.tolist(), dtype=torch.float32), "id": name}
