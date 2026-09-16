import argparse
import json
import math
import sys
from collections import deque
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import tifffile as tiff
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from PIL import Image, ImageDraw

from models import build_model
from tdbi_dg_change.data import load_rgb_tif, normalize_image_tensor, read_optional_change_mask


def _load_simple_tokenizer_class(repo_root):
    import importlib.util
    candidates = [
        repo_root / "sclip" / "simple_tokenizer.py",
        repo_root / "clip" / "simple_tokenizer.py",
        repo_root / "datasets" / "tokenizer.py",
        repo_root / "models" / "clip" / "simple_tokenizer.py",
        repo_root / "models" / "tcl" / "clip" / "simple_tokenizer.py",
    ]
    seen = {str(x) for x in candidates}
    for path in sorted(repo_root.rglob("simple_tokenizer.py")):
        key = str(path)
        if key not in seen:
            candidates.append(path)
            seen.add(key)
    for path in candidates:
        if not path.is_file():
            continue
        spec = importlib.util.spec_from_file_location("_tcl_simple_tokenizer", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if hasattr(mod, "SimpleTokenizer"):
            return mod.SimpleTokenizer
    raise RuntimeError("Cannot find SimpleTokenizer under " + str(repo_root))


def load_text_transform(context_length=77):
    SimpleTokenizer = _load_simple_tokenizer_class(Path.cwd().resolve())
    tokenizer = SimpleTokenizer()
    sot_token = tokenizer.encoder["<|startoftext|>"]
    eot_token = tokenizer.encoder["<|endoftext|>"]
    context_length = int(context_length)

    def transform(text):
        single = isinstance(text, str)
        texts = [text] if single else list(text)
        out = torch.zeros(len(texts), context_length, dtype=torch.long)
        for i, value in enumerate(texts):
            tokens = [sot_token] + tokenizer.encode(str(value)) + [eot_token]
            if len(tokens) > context_length:
                tokens = tokens[:context_length]
                tokens[-1] = eot_token
            out[i, :len(tokens)] = torch.tensor(tokens, dtype=torch.long)
        return out[0] if single else out

    return transform


def load_tcl(checkpoint, device):
    cfg = OmegaConf.load(str(Path(__file__).resolve().parents[2] / "configs/tcl.yml"))
    tcl = build_model(cfg.model)
    ckpt = torch.load(checkpoint, map_location="cpu")
    state = ckpt["model"] if "model" in ckpt else ckpt
    tcl.load_state_dict(state, strict=False)
    tcl.to(device).eval()
    return tcl


def load_row(manifest, split="test", index=0, sample_id=None):
    rows = json.loads(Path(manifest).read_text())
    if sample_id:
        for row in rows:
            sid = f"{row['zone']}_{row['image_id']}"
            if sid == sample_id or row["image_id"] == sample_id:
                return row
        raise ValueError(f"sample not found: {sample_id}")
    rows = [r for r in rows if r.get("split") == split]
    if not rows:
        raise ValueError(f"No rows for split {split}")
    return rows[index]


def tensor_to_np(tensor, dtype=np.float32):
    return np.array(tensor.detach().cpu().tolist(), dtype=dtype)

def normalize01(x, eps=1e-6):
    x = np.asarray(x, dtype=np.float32)
    lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    return np.clip((x - lo) / max(hi - lo, eps), 0, 1)


def robust_whiten(x, clip=6.0):
    """Median/MAD normalization, a cheap approximation of removing global bias."""
    x = np.asarray(x, dtype=np.float32)
    med = float(np.nanmedian(x))
    mad = float(np.nanmedian(np.abs(x - med))) + 1e-6
    z = (x - med) / mad
    z = np.clip(z, -clip, clip)
    return z.astype(np.float32)


def robust_anomaly_score(channels):
    z = [np.maximum(robust_whiten(c), 0.0) for c in channels]
    return normalize01(np.mean(np.stack(z, axis=0), axis=0))


def mahalanobis_anomaly_score(channels, eps=1e-3):
    """PCA-style channel decorrelation without iterative RPCA/SVD per window."""
    feats = np.stack([robust_whiten(c) for c in channels], axis=0).astype(np.float32)
    c, h, w = feats.shape
    x = feats.reshape(c, -1).T
    mu = np.median(x, axis=0, keepdims=True)
    xc = x - mu
    cov = np.cov(xc, rowvar=False).astype(np.float32)
    cov = cov + np.eye(c, dtype=np.float32) * eps
    inv = np.linalg.pinv(cov).astype(np.float32)
    dist = np.sqrt(np.maximum(np.einsum("nc,cd,nd->n", xc, inv, xc), 0.0))
    return normalize01(dist.reshape(h, w))


def torch_normalize01(x, eps=1e-6):
    b = x.shape[0]
    flat = x.flatten(1)
    lo = flat.min(dim=1).values.view(b, 1, 1, 1)
    hi = flat.max(dim=1).values.view(b, 1, 1, 1)
    return ((x - lo) / (hi - lo).clamp_min(eps)).clamp(0, 1)


def smooth_torch(x, kernel):
    kernel = int(kernel)
    if kernel <= 1:
        return x
    if kernel % 2 == 0:
        kernel += 1
    return F.avg_pool2d(x, kernel, stride=1, padding=kernel // 2)


def sobel_np(gray):
    gray = gray.astype(np.float32)
    p = np.pad(gray, 1, mode="edge")
    gx = (
        -p[:-2, :-2] + p[:-2, 2:]
        -2 * p[1:-1, :-2] + 2 * p[1:-1, 2:]
        -p[2:, :-2] + p[2:, 2:]
    )
    gy = (
        -p[:-2, :-2] - 2 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]
    )
    return np.sqrt(gx * gx + gy * gy + 1e-6)


def colorize_sem(sem, pal):
    sem = np.clip(sem, 0, len(pal) - 1)
    return pal[sem]


def title(im, text):
    im = im.convert("RGB")
    canvas = Image.new("RGB", (im.width, im.height + 26), "white")
    canvas.paste(im, (0, 26))
    ImageDraw.Draw(canvas).text((6, 6), text[:85], fill=(0, 0, 0))
    return canvas


def to_hwc(arr):
    arr = np.asarray(arr)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[0] <= 8 and arr.shape[-1] > 8:
        arr = np.moveaxis(arr, 0, -1)
    return arr


def is_lfs_pointer(path):
    path = Path(path)
    if not path.is_file():
        return True
    with path.open("rb") as f:
        return f.read(80).startswith(b"version https://git-lfs.github.com/spec")


def load_eval_semantic_map(path, pal, image_size):
    path = Path(path)
    if not path.is_file() or is_lfs_pointer(path):
        return None
    arr = to_hwc(tiff.imread(path))
    if arr.ndim == 3 and arr.shape[-1] >= 3:
        rgb = arr[..., :3]
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        im = Image.fromarray(rgb).convert("RGB")
    else:
        sem = np.asarray(arr).squeeze()
        if sem.ndim != 2:
            return None
        sem = sem.astype(np.int64)
        sem[(sem < 0) | (sem >= len(pal))] = 0
        im = Image.fromarray(colorize_sem(sem, pal)).convert("RGB")
    return im.resize((image_size, image_size), Image.NEAREST)


def find_eval_change_mask(row):
    candidates = []
    if row.get("change_mask"):
        candidates.append(Path(row["change_mask"]))
    if row.get("sample_dir"):
        candidates.append(Path(row["sample_dir"]) / "change_mask.png")
    for path in candidates:
        if path.is_file() and not is_lfs_pointer(path):
            return path
    return None


def find_eval_semantic_maps(row):
    if not row.get("sample_dir"):
        return None, None
    sample_dir = Path(row["sample_dir"])
    return sample_dir / "M1.tif", sample_dir / "M2.tif"


def caption_scale(text):
    t = str(text).lower()
    if any(w in t for w in ["tiny", "very small", "single", "spot"]):
        return "tiny"
    if any(w in t for w in ["small", "few", "narrow", "thin", "segment", "patch", "isolated"]):
        return "small"
    if any(w in t for w in ["large", "many", "wide", "whole", "entire"]):
        return "large"
    if any(w in t for w in ["area", "region", "field", "several", "cluster"]):
        return "area"
    return "default"


def area_range_from_caption(text, override_min=None, override_max=None):
    scale = caption_scale(text)
    table = {
        "tiny": (0.002, 0.035),
        "small": (0.004, 0.065),
        "area": (0.015, 0.18),
        "large": (0.04, 0.35),
        "default": (0.006, 0.12),
    }
    lo, hi = table[scale]
    if override_min is not None and override_min >= 0:
        lo = float(override_min)
    if override_max is not None and override_max > 0:
        hi = float(override_max)
    return lo, hi, scale


def dynamic_location_prior(text, size):
    t = str(text).lower()
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    xx = xx / max(size - 1, 1)
    yy = yy / max(size - 1, 1)

    cx, cy = 0.5, 0.5
    has_h = has_v = False
    if any(w in t for w in ["left", "west"]):
        cx, has_h = 0.18, True
    if any(w in t for w in ["right", "east"]):
        cx, has_h = 0.82, True
    if any(w in t for w in ["top", "upper", "north"]):
        cy, has_v = 0.18, True
    if any(w in t for w in ["bottom", "lower", "south"]):
        cy, has_v = 0.82, True
    if any(w in t for w in ["center", "centre", "middle", "central"]):
        cx, cy, has_h, has_v = 0.5, 0.5, True, True

    scale = caption_scale(t)
    sigma = {
        "tiny": 0.12,
        "small": 0.16,
        "area": 0.28,
        "large": 0.38,
        "default": 0.24,
    }[scale]
    sx = sigma if has_h else 0.75
    sy = sigma if has_v else 0.75
    if not has_h and not has_v:
        return np.ones((size, size), dtype=np.float32)
    prior = np.exp(-(((xx - cx) ** 2) / (2 * sx ** 2) + ((yy - cy) ** 2) / (2 * sy ** 2)))
    return normalize01(prior).astype(np.float32)


def otsu_threshold(x):
    vals = np.asarray(x, dtype=np.float32)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.5
    hist, edges = np.histogram(vals, bins=128, range=(0, 1))
    hist = hist.astype(np.float64)
    p = hist / max(hist.sum(), 1.0)
    centers = (edges[:-1] + edges[1:]) * 0.5
    omega = np.cumsum(p)
    mu = np.cumsum(p * centers)
    mu_t = mu[-1]
    sigma = (mu_t * omega - mu) ** 2 / np.maximum(omega * (1 - omega), 1e-12)
    return float(centers[int(np.nanargmax(sigma))])


def connected_components(mask):
    mask = np.asarray(mask, dtype=bool)
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    comps = []
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or seen[y, x]:
                continue
            q = deque([(y, x)])
            seen[y, x] = True
            coords = []
            while q:
                cy, cx = q.popleft()
                coords.append((cy, cx))
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        q.append((ny, nx))
            comps.append(coords)
    return comps


def select_components(
    score,
    loc_prior,
    min_area,
    max_area,
    threshold=None,
    threshold_quantile=0.80,
    compact_weight=0.0,
):
    h, w = score.shape
    n = h * w
    min_px = max(4, int(min_area * n))
    max_px = max(min_px, int(max_area * n))
    if threshold is None:
        threshold = max(otsu_threshold(score), float(np.quantile(score, threshold_quantile)))
    thresholds = sorted(set([
        float(threshold),
        float(np.quantile(score, max(0.50, threshold_quantile - 0.06))),
        float(np.quantile(score, threshold_quantile)),
        float(np.quantile(score, 0.88)),
        float(np.quantile(score, 0.92)),
        float(np.quantile(score, 0.96)),
    ]), reverse=True)

    best_mask = np.zeros_like(score, dtype=bool)
    best_obj = -1e9
    best_meta = {}
    for thr in thresholds:
        comps = connected_components(score >= thr)
        items = []
        for coords in comps:
            ys = np.array([p[0] for p in coords], dtype=np.int64)
            xs = np.array([p[1] for p in coords], dtype=np.int64)
            area = len(coords)
            if area < max(4, min_px // 5):
                continue
            mean_score = float(score[ys, xs].mean())
            mean_loc = float(loc_prior[ys, xs].mean())
            compact = area / max((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1), 1)
            rank = mean_score + 0.25 * mean_loc + compact_weight * compact
            items.append((rank, area, ys, xs, mean_score, mean_loc, compact))
        items.sort(key=lambda x: x[0], reverse=True)
        current = np.zeros_like(score, dtype=bool)
        total = 0
        selected = []
        for rank, area, ys, xs, mean_score, mean_loc, compact in items:
            if total + area > max_px and total >= min_px:
                continue
            if total + area > max_px * 1.25:
                continue
            current[ys, xs] = True
            total += area
            selected.append((rank, area, mean_score, mean_loc, compact))
            if total >= min_px and total >= 0.6 * max_px:
                break
        if total == 0:
            continue
        selected_score = float(score[current].mean())
        loc_score = float(loc_prior[current].mean())
        area_ratio = total / n
        area_penalty = 0.0
        if area_ratio < min_area:
            area_penalty = (min_area - area_ratio) * 2
        if area_ratio > max_area:
            area_penalty = (area_ratio - max_area) * 2
        obj = selected_score + 0.20 * loc_score - area_penalty
        if obj > best_obj:
            best_obj = obj
            best_mask = current.copy()
            best_meta = {
                "threshold": thr,
                "area_ratio": area_ratio,
                "components": len(selected),
                "mean_score": selected_score,
                "mean_loc": loc_score,
                "objective": obj,
            }
    if best_mask.sum() == 0:
        keep = min(max((min_area + max_area) * 0.5, 1e-4), 0.5)
        thr = float(np.quantile(score, 1 - keep))
        best_mask = score >= thr
        best_meta = {
            "threshold": thr,
            "area_ratio": float(best_mask.mean()),
            "components": -1,
            "mean_score": float(score[best_mask].mean()) if best_mask.any() else 0.0,
            "mean_loc": float(loc_prior[best_mask].mean()) if best_mask.any() else 0.0,
            "objective": -999.0,
        }
    return best_mask, best_meta


@torch.no_grad()
def dg_masks(tcl, image, tokens, text_is_token=True, apply_pamr=False, kp_w=0.3):
    masks, simmap = tcl.generate_masks(
        image,
        tokens,
        text_is_token=text_is_token,
        apply_pamr=apply_pamr,
        kp_w=kp_w,
    )
    return masks.float().clamp(0, 1), simmap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--class-map", required=True)
    ap.add_argument("--tcl-checkpoint", default="checkpoints/tcl.pth")
    ap.add_argument("--split", default="test")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--sample-id")
    ap.add_argument("--out", required=True)
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--kp-w", type=float, default=0.3)
    ap.add_argument("--apply-pamr", action="store_true")
    ap.add_argument("--source-power", type=float, default=1.4)
    ap.add_argument("--target-power", type=float, default=1.4)
    ap.add_argument("--objectness-power", type=float, default=1.0)
    ap.add_argument("--rgb-weight", type=float, default=0.25)
    ap.add_argument("--edge-weight", type=float, default=0.15)
    ap.add_argument("--dg-change-weight", type=float, default=0.60)
    ap.add_argument("--score-smooth", type=int, default=5)
    ap.add_argument(
        "--fusion-mode",
        default="weighted",
        choices=["weighted", "objectness", "mahalanobis", "multiply"],
        help="weighted is the new additive default; multiply reproduces the old strong gate.",
    )
    ap.add_argument("--w-objectness", type=float, default=0.60)
    ap.add_argument("--w-robust", type=float, default=0.20)
    ap.add_argument("--w-mahalanobis", type=float, default=0.00)
    ap.add_argument("--w-semantic", type=float, default=0.15)
    ap.add_argument("--w-location", type=float, default=0.05)
    ap.add_argument(
        "--anomaly-channel-mode",
        default="independent",
        choices=["independent", "all"],
        help="independent removes already-fused sem/objectness channels for cleaner Mahalanobis ablation.",
    )
    ap.add_argument("--threshold-quantile", type=float, default=0.80)
    ap.add_argument("--cc-compact-weight", type=float, default=0.0)
    ap.add_argument("--min-area", type=float, default=-1.0)
    ap.add_argument("--max-area", type=float, default=-1.0)
    ap.add_argument("--show-gt", action="store_true")
    ap.add_argument("--show-sem", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    row = load_row(args.manifest, args.split, args.index, args.sample_id)
    class_map = json.loads(Path(args.class_map).read_text())
    class_names = class_map["class_names"]
    class_to_id = class_map["class_to_id"]
    pal = np.array(class_map["palette"], dtype=np.uint8)
    source_id = int(class_to_id[row["source"]])
    target_id = int(class_to_id[row["target"]])

    tokenizer = load_text_transform()
    prompts = [
        f"aerial remote sensing image of {row['source']}",
        f"aerial remote sensing image of {row['target']}",
    ]
    tokens = tokenizer(prompts).to(device)
    tcl = load_tcl(args.tcl_checkpoint, device)

    i1_pil = load_rgb_tif(row["i1"]).resize((args.image_size, args.image_size), Image.BICUBIC)
    i2_pil = load_rgb_tif(row["i2"]).resize((args.image_size, args.image_size), Image.BICUBIC)
    i1 = normalize_image_tensor(i1_pil).unsqueeze(0).to(device)
    i2 = normalize_image_tensor(i2_pil).unsqueeze(0).to(device)

    m1, _ = dg_masks(tcl, i1, tokens, text_is_token=True, apply_pamr=args.apply_pamr, kp_w=args.kp_w)
    m2, _ = dg_masks(tcl, i2, tokens, text_is_token=True, apply_pamr=args.apply_pamr, kp_w=args.kp_w)
    # channel 0: source, channel 1: target
    m1_src = m1[:, 0:1]
    m1_tgt = m1[:, 1:2]
    m2_src = m2[:, 0:1]
    m2_tgt = m2[:, 1:2]

    src_drop = (m1_src - m2_src).clamp_min(0)
    tgt_gain = (m2_tgt - m1_tgt).clamp_min(0)
    sem = torch.sqrt((m1_src * m2_tgt).clamp_min(0) + 1e-6)
    sem = sem * (0.08 + src_drop).pow(args.source_power)
    sem = sem * (0.08 + tgt_gain).pow(args.target_power)
    sem = torch_normalize01(smooth_torch(sem, args.score_smooth))

    i1_np = np.asarray(i1_pil).astype(np.float32) / 255.0
    i2_np = np.asarray(i2_pil).astype(np.float32) / 255.0
    rgb_diff = normalize01(np.abs(i1_np - i2_np).mean(axis=2))
    edge_diff = normalize01(np.abs(sobel_np(i1_np.mean(axis=2)) - sobel_np(i2_np.mean(axis=2))))
    dg_change = torch_normalize01((src_drop + tgt_gain + (m1_tgt - m2_tgt).abs() + (m1_src - m2_src).abs()) * 0.25)
    dg_change_np = tensor_to_np(dg_change[0, 0])
    objectness = normalize01(args.dg_change_weight * dg_change_np + args.rgb_weight * rgb_diff + args.edge_weight * edge_diff)

    loc_prior = dynamic_location_prior(row["instruction"], args.image_size)
    sem_np = tensor_to_np(sem[0, 0])
    src_drop_np = tensor_to_np(src_drop[0, 0])
    tgt_gain_np = tensor_to_np(tgt_gain[0, 0])
    m_src_abs_np = tensor_to_np((m1_src - m2_src).abs()[0, 0])
    m_tgt_abs_np = tensor_to_np((m1_tgt - m2_tgt).abs()[0, 0])
    if args.anomaly_channel_mode == "independent":
        anomaly_channels = [
            rgb_diff,
            edge_diff,
            src_drop_np,
            tgt_gain_np,
            m_src_abs_np,
            m_tgt_abs_np,
        ]
    else:
        anomaly_channels = [
            rgb_diff,
            edge_diff,
            dg_change_np,
            src_drop_np,
            tgt_gain_np,
            m_src_abs_np,
            m_tgt_abs_np,
            sem_np,
            objectness,
        ]
    robust_score = robust_anomaly_score(anomaly_channels)
    mahal_score = mahalanobis_anomaly_score(anomaly_channels)

    if args.fusion_mode == "multiply":
        score = normalize01(sem_np * np.power(0.15 + objectness, args.objectness_power) * (0.20 + loc_prior))
    elif args.fusion_mode == "objectness":
        score = normalize01(objectness)
    elif args.fusion_mode == "mahalanobis":
        score = normalize01(
            0.50 * objectness
            + 0.30 * mahal_score
            + 0.10 * robust_score
            + 0.07 * sem_np
            + 0.03 * loc_prior
        )
    else:
        weight_sum = max(
            args.w_objectness + args.w_robust + args.w_mahalanobis + args.w_semantic + args.w_location,
            1e-6,
        )
        raw_score = (
            args.w_objectness * objectness
            + args.w_robust * robust_score
            + args.w_mahalanobis * mahal_score
            + args.w_semantic * sem_np
            + args.w_location * loc_prior
        ) / weight_sum
        score = normalize01(raw_score)
    if args.score_smooth > 1:
        score_t = torch.tensor(score.tolist(), dtype=torch.float32)[None, None]
        score = normalize01(tensor_to_np(smooth_torch(score_t, args.score_smooth)[0, 0]))

    min_area, max_area, scale = area_range_from_caption(row["instruction"], args.min_area, args.max_area)
    mask, meta = select_components(
        score,
        loc_prior,
        min_area,
        max_area,
        threshold_quantile=args.threshold_quantile,
        compact_weight=args.cc_compact_weight,
    )

    src_map = np.zeros_like(mask, dtype=np.uint8)
    tgt_map = np.zeros_like(mask, dtype=np.uint8)
    src_map[mask] = source_id
    tgt_map[mask] = target_id
    src_color = colorize_sem(src_map, pal)
    tgt_color = colorize_sem(tgt_map, pal)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    arrays = {
        "dg_t1_source": tensor_to_np(m1_src[0, 0]),
        "dg_t2_source": tensor_to_np(m2_src[0, 0]),
        "dg_t1_target": tensor_to_np(m1_tgt[0, 0]),
        "dg_t2_target": tensor_to_np(m2_tgt[0, 0]),
        "source_drop": tensor_to_np(src_drop[0, 0]),
        "target_gain": tensor_to_np(tgt_gain[0, 0]),
        "semantic_score": sem_np,
        "objectness": objectness,
        "robust_anomaly": robust_score,
        "mahalanobis_anomaly": mahal_score,
        "location_prior": loc_prior,
        "change_score": score,
    }
    for name, arr in arrays.items():
        Image.fromarray((normalize01(arr) * 255).astype(np.uint8)).save(out / f"{name}.png")
    Image.fromarray(mask.astype(np.uint8) * 255).save(out / "dg_change_binary.png")
    Image.fromarray(src_color).save(out / "dg_change_t1_color.png")
    Image.fromarray(tgt_color).save(out / "dg_change_t2_color.png")

    panels = [
        title(i1_pil.resize((256, 256)), "T1 image"),
        title(i2_pil.resize((256, 256)), "T2 image"),
    ]
    if args.show_gt:
        gt_path = find_eval_change_mask(row)
        gt = read_optional_change_mask(gt_path, args.image_size) if gt_path is not None else None
        if gt is not None:
            Image.fromarray((gt * 255).astype(np.uint8)).save(out / "gt_change_mask.png")
            panels.append(title(Image.fromarray((gt * 255).astype(np.uint8)).convert("RGB").resize((256, 256)), "GT change (eval only)"))
    if args.show_sem:
        m1_path, m2_path = find_eval_semantic_maps(row)
        g1 = load_eval_semantic_map(m1_path, pal, args.image_size) if m1_path is not None else None
        g2 = load_eval_semantic_map(m2_path, pal, args.image_size) if m2_path is not None else None
        if g1 is not None:
            g1.save(out / "gt_t1_sem_color.png")
            panels.append(title(g1.resize((256, 256), Image.NEAREST), "GT T1 sem (eval only)"))
        if g2 is not None:
            g2.save(out / "gt_t2_sem_color.png")
            panels.append(title(g2.resize((256, 256), Image.NEAREST), "GT T2 sem (eval only)"))
    panels.extend([
        title(Image.fromarray((arrays["dg_t1_source"] * 255).astype(np.uint8)).convert("RGB").resize((256, 256), Image.BICUBIC), f"Dg T1 source: {row['source']}"),
        title(Image.fromarray((arrays["dg_t2_target"] * 255).astype(np.uint8)).convert("RGB").resize((256, 256), Image.BICUBIC), f"Dg T2 target: {row['target']}"),
        title(Image.fromarray((sem_np * 255).astype(np.uint8)).convert("RGB").resize((256, 256), Image.BICUBIC), "semantic change score"),
        title(Image.fromarray((objectness * 255).astype(np.uint8)).convert("RGB").resize((256, 256), Image.BICUBIC), "temporal objectness"),
        title(Image.fromarray((robust_score * 255).astype(np.uint8)).convert("RGB").resize((256, 256), Image.BICUBIC), "robust anomaly"),
        title(Image.fromarray((mahal_score * 255).astype(np.uint8)).convert("RGB").resize((256, 256), Image.BICUBIC), "mahalanobis anomaly"),
        title(Image.fromarray((loc_prior * 255).astype(np.uint8)).convert("RGB").resize((256, 256), Image.BICUBIC), f"dynamic location ({scale})"),
        title(Image.fromarray((score * 255).astype(np.uint8)).convert("RGB").resize((256, 256), Image.BICUBIC), "final score"),
        title(Image.fromarray(mask.astype(np.uint8) * 255).convert("RGB").resize((256, 256), Image.NEAREST), "adaptive CC mask"),
        title(Image.fromarray(src_color).resize((256, 256), Image.NEAREST), f"T1: {row['source']}"),
        title(Image.fromarray(tgt_color).resize((256, 256), Image.NEAREST), f"T2: {row['target']}"),
    ])
    grid = Image.new("RGB", (256 * len(panels), 282), "white")
    for i, panel in enumerate(panels):
        grid.paste(panel, (i * 256, 0))
    grid.save(out / "grid.png")

    with (out / "meta.txt").open("w", encoding="utf-8") as f:
        f.write(f"sample: {row['zone']}_{row['image_id']}\n")
        f.write(f"split: {row['split']}\n")
        f.write(f"instruction: {row['instruction']}\n")
        f.write(f"source: {row['source']} ({source_id})\n")
        f.write(f"target: {row['target']} ({target_id})\n")
        f.write(f"prompts: {prompts}\n")
        f.write(f"caption_scale: {scale}\n")
        f.write(f"area_range: {min_area:.6f}, {max_area:.6f}\n")
        f.write(f"mask_area: {float(mask.mean()):.6f}\n")
        f.write(f"component_meta: {json.dumps(meta, ensure_ascii=False)}\n")
        f.write(f"fusion_mode: {args.fusion_mode}\n")
        f.write(
            "fusion_weights: "
            f"objectness={args.w_objectness}, robust={args.w_robust}, "
            f"mahalanobis={args.w_mahalanobis}, semantic={args.w_semantic}, "
            f"location={args.w_location}\n"
        )
        f.write(f"anomaly_channel_mode: {args.anomaly_channel_mode}\n")
        f.write(f"threshold_quantile: {args.threshold_quantile}\n")
        f.write(f"cc_compact_weight: {args.cc_compact_weight}\n")
        f.write(f"kp_w: {args.kp_w}\n")
        f.write(f"apply_pamr: {args.apply_pamr}\n")
    print("saved:", out)


if __name__ == "__main__":
    main()
