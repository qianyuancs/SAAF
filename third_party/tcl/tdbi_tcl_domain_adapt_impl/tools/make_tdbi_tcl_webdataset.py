import argparse
import io
import json
import random
import re
import tarfile
from pathlib import Path

import numpy as np
import tifffile as tiff
from PIL import Image


REQUIRED_IMAGE_FILES = ("I1.tif", "I2.tif")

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

PROMPT_TEMPLATES = [
    "aerial remote sensing image of {class_name}",
    "satellite image containing {class_name}",
    "high-resolution aerial image of {class_name}",
    "remote sensing scene with {class_name}",
]


def canonicalize_class(name):
    key = re.sub(r"\s+", " ", str(name).strip().lower().replace("_", " "))
    return FLAIR_ALIAS_TO_CLASS.get(key, "other")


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


def find_zones(data_roots):
    zones = []
    seen = set()
    for value in data_roots:
        root = Path(value)
        candidates = [root] if (root / "all_instructions.json").is_file() else sorted(root.glob("Z*"))
        for zone in candidates:
            if not zone.is_dir() or not (zone / "all_instructions.json").is_file():
                continue
            key = str(zone.resolve())
            if key in seen:
                continue
            zones.append(zone)
            seen.add(key)
    return zones


def to_hwc(arr):
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[..., None]
    if arr.ndim == 3 and arr.shape[0] <= 8 and arr.shape[-1] > 8:
        arr = np.moveaxis(arr, 0, -1)
    return arr


def load_rgb_tif(path, image_size):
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
    image = Image.fromarray(out).convert("RGB")
    if image_size and image_size > 0:
        image.thumbnail((image_size, image_size), Image.BICUBIC)
    return image


def clean_text(text):
    return re.sub(r"\s+", " ", str(text).strip())


def prompt_for(class_name, mode, template_id=0):
    if mode == "simple":
        return f"aerial remote sensing image of {class_name}"
    if mode == "templates":
        return PROMPT_TEMPLATES[template_id % len(PROMPT_TEMPLATES)].format(class_name=class_name)
    raise ValueError(f"Unknown prompt mode: {mode}")


def collect_records(data_roots, prompt_mode, prompt_repeats, seed):
    rng = random.Random(seed)
    records = []
    zone_counts = {}
    for zone in find_zones(data_roots):
        data = json.loads((zone / "all_instructions.json").read_text())
        by_id = {x["image_id"]: x for x in data}
        zone_n = 0
        for sample_dir in sorted(zone.glob("IMG_*")):
            if not sample_dir.is_dir() or not sample_has_images(sample_dir):
                continue
            item = by_id.get(sample_dir.name)
            if not item:
                continue
            raw_source = clean_text(item.get("source", ""))
            raw_target = clean_text(item.get("target", ""))
            instruction = clean_text(item.get("instruction", ""))
            if not raw_source or not raw_target or not instruction:
                continue
            source = canonicalize_class(raw_source)
            target = canonicalize_class(raw_target)
            for repeat in range(prompt_repeats):
                records.append({
                    "image_path": str((sample_dir / "I1.tif").resolve()),
                    "text": prompt_for(source, prompt_mode, repeat),
                    "zone": zone.name,
                    "image_id": sample_dir.name,
                    "time": "I1",
                    "class_name": source,
                    "raw_class": raw_source,
                    "instruction": instruction,
                })
                records.append({
                    "image_path": str((sample_dir / "I2.tif").resolve()),
                    "text": prompt_for(target, prompt_mode, repeat),
                    "zone": zone.name,
                    "image_id": sample_dir.name,
                    "time": "I2",
                    "class_name": target,
                    "raw_class": raw_target,
                    "instruction": instruction,
                })
            zone_n += 1
        zone_counts[zone.name] = zone_n
    rng.shuffle(records)
    return records, zone_counts


def add_bytes_to_tar(tar, name, data):
    info = tarfile.TarInfo(name=name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def write_webdataset(records, out_dir, shard_size, image_size, jpeg_quality):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.glob("tdbi-train-*.tar")):
        raise FileExistsError(f"Use a new WebDataset directory: {out_dir}")

    shard = None
    tar = None
    shard_count = 0
    written = 0
    for idx, rec in enumerate(records):
        if idx % shard_size == 0:
            if tar is not None:
                tar.close()
            shard_name = out_dir / f"tdbi-train-{shard_count:06d}.tar"
            tar = tarfile.open(shard_name, "w")
            shard_count += 1

        key = f"{idx:09d}"
        image = load_rgb_tif(rec["image_path"], image_size=image_size)
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
        add_bytes_to_tar(tar, f"{key}.jpg", buf.getvalue())
        add_bytes_to_tar(tar, f"{key}.txt", rec["text"].encode("utf-8"))
        add_bytes_to_tar(tar, f"{key}.json", json.dumps(rec, ensure_ascii=False).encode("utf-8"))
        written += 1

    if tar is not None:
        tar.close()
    return written, shard_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-roots", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--shard-size", type=int, default=1000)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--prompt-mode", choices=["simple", "templates"], default="templates")
    parser.add_argument("--prompt-repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if Path(args.out_dir).exists() and any(Path(args.out_dir).iterdir()):
        raise FileExistsError(f"Use a new output directory: {args.out_dir}")

    records, zone_counts = collect_records(
        args.data_roots,
        prompt_mode=args.prompt_mode,
        prompt_repeats=args.prompt_repeats,
        seed=args.seed,
    )
    if not records:
        raise SystemExit("No usable I1/I2 image-text pairs found.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        written, shard_count = 0, 0
    else:
        written, shard_count = write_webdataset(
            records,
            out_dir=out_dir,
            shard_size=args.shard_size,
            image_size=args.image_size,
            jpeg_quality=args.jpeg_quality,
        )

    class_counts = {}
    for rec in records:
        class_counts[rec["class_name"]] = class_counts.get(rec["class_name"], 0) + 1

    metadata = {
        "num_samples": len(records),
        "written_samples": written,
        "num_shards": shard_count,
        "shard_size": args.shard_size,
        "image_size": args.image_size,
        "prompt_mode": args.prompt_mode,
        "prompt_repeats": args.prompt_repeats,
        "zone_counts": zone_counts,
        "class_counts": dict(sorted(class_counts.items())),
        "data_roots": args.data_roots,
        "note": "TCL domain-adaptation webdataset. No change_mask/M1/M2 is read.",
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
    with (out_dir / "samples.tsv").open("w", encoding="utf-8") as f:
        f.write("idx\tzone\timage_id\ttime\tclass_name\traw_class\ttext\timage_path\n")
        for idx, rec in enumerate(records):
            f.write(
                f"{idx}\t{rec['zone']}\t{rec['image_id']}\t{rec['time']}\t"
                f"{rec['class_name']}\t{rec['raw_class']}\t{rec['text']}\t{rec['image_path']}\n"
            )

    print("records:", len(records))
    print("written:", written)
    print("shards:", shard_count)
    print("saved:", out_dir / "metadata.json")
    print("saved:", out_dir / "samples.tsv")
    print("zone_counts:")
    for zone, count in sorted(zone_counts.items()):
        print(f"  {zone}: {count}")


if __name__ == "__main__":
    main()
