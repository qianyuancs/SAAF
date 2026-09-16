import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

INF_PATH = REPO_ROOT / "tdbi_tcl_dg_change_localization_impl/tools/infer_dg_change.py"
spec = importlib.util.spec_from_file_location("infer_dg_change_fast_src", INF_PATH)
inf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inf)


def load_manifest_rows(path, split):
    obj = json.load(open(path))
    if isinstance(obj, list):
        rows = obj
    else:
        rows = []
        for v in obj.values():
            if isinstance(v, list):
                rows.extend(v)
    if split != "all":
        rows = [r for r in rows if r.get("split") == split]
    return rows


def sample_id(row):
    if "zone" in row:
        return f"{row['zone']}_{row['image_id']}"
    return str(row["image_id"])


def load_rgb_any(path):
    path = str(path)
    try:
        return inf.load_rgb_tif(path).convert("RGB")
    except Exception:
        return Image.open(path).convert("RGB")


def save_score_png(arr, path):
    arr = np.asarray(arr, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    arr = np.clip(arr, 0.0, 1.0)
    Image.fromarray((arr * 255.0).round().astype(np.uint8)).save(path)

def to_jsonable(x):
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def row_is_nochange(row):
    if bool(row.get("is_nochange")):
        return True
    source = str(row.get("source", "")).strip().lower()
    target = str(row.get("target", "")).strip().lower()
    if source == "other" and target == "other":
        return True
    text = str(row.get("instruction", "")).strip().lower()
    phrases = [
        "no difference", "no visible change", "no change",
        "nothing has changed", "almost nothing has changed",
        "scenes seem identical", "same as before", "unchanged",
    ]
    return any(p in text for p in phrases)


@torch.no_grad()
def infer_one(row, tcl, tokenizer, class_map, args, device):
    sid = sample_id(row)

    if row_is_nochange(row):
        score = np.zeros(
            (args.image_size, args.image_size), dtype=np.float32
        )
        mask = np.zeros_like(score, dtype=bool)
        meta = {
            "sample": sid,
            "source": row.get("source", "other"),
            "target": row.get("target", "other"),
            "instruction": row.get("instruction", ""),
            "teacher": "ablation_tcl_rgb_arithmetic_v1",
            "formula": "(TCL_change + RGB_difference) / 2",
            "is_nochange": True,
            "final_minmax_normalization": False,
            "selected_area": 0.0,
            "score_mean": 0.0,
            "score_max": 0.0,
        }
        return score, mask, meta

    prompts = [
        f"aerial remote sensing image of {row['source']}",
        f"aerial remote sensing image of {row['target']}",
    ]
    tokens = tokenizer(prompts).to(device)

    i1_pil = load_rgb_any(row["i1"]).resize(
        (args.image_size, args.image_size), Image.BICUBIC
    )
    i2_pil = load_rgb_any(row["i2"]).resize(
        (args.image_size, args.image_size), Image.BICUBIC
    )
    i1 = inf.normalize_image_tensor(i1_pil).unsqueeze(0).to(device)
    i2 = inf.normalize_image_tensor(i2_pil).unsqueeze(0).to(device)

    m1, _ = inf.dg_masks(
        tcl, i1, tokens, text_is_token=True,
        apply_pamr=args.apply_pamr, kp_w=args.kp_w,
    )
    m2, _ = inf.dg_masks(
        tcl, i2, tokens, text_is_token=True,
        apply_pamr=args.apply_pamr, kp_w=args.kp_w,
    )

    m1_src, m1_tgt = m1[:, 0:1], m1[:, 1:2]
    m2_src, m2_tgt = m2[:, 0:1], m2[:, 1:2]

    source_drop = (m1_src - m2_src).clamp_min(0)
    target_gain = (m2_tgt - m1_tgt).clamp_min(0)

    tcl_change = inf.torch_normalize01(
        (
            source_drop
            + target_gain
            + (m1_tgt - m2_tgt).abs()
            + (m1_src - m2_src).abs()
        ) * 0.25
    )
    tcl_change = inf.tensor_to_np(tcl_change[0, 0])

    rgb1 = np.asarray(i1_pil).astype(np.float32) / 255.0
    rgb2 = np.asarray(i2_pil).astype(np.float32) / 255.0
    rgb_difference = inf.normalize01(
        np.abs(rgb2 - rgb1).mean(axis=2)
    )

    # Arithmetic-fusion teacher ablation. No final min-max.
    score = np.clip(
        0.5 * (tcl_change + rgb_difference), 0.0, 1.0
    ).astype(np.float32)

    if args.score_smooth > 1:
        score_t = torch.from_numpy(score)[None, None]
        score = inf.tensor_to_np(
            inf.smooth_torch(score_t, args.score_smooth)[0, 0]
        )
    score = np.clip(
        np.nan_to_num(score, nan=0.0, posinf=1.0, neginf=0.0),
        0.0, 1.0,
    ).astype(np.float32)

    try:
        loc_prior = inf.dynamic_location_prior(
            row.get("instruction", ""), args.image_size
        )
        loc_error = None
    except Exception as error:
        loc_prior = np.ones_like(score, dtype=np.float32)
        loc_error = repr(error)

    try:
        min_area, max_area, scale = inf.area_range_from_caption(
            row.get("instruction", ""),
            args.min_area, args.max_area,
        )
        area_error = None
    except Exception as error:
        min_area = args.min_area if args.min_area > 0 else 0.0005
        max_area = args.max_area if args.max_area > 0 else 0.12
        scale = 1.0
        area_error = repr(error)

    # Diagnostic binary only. change_score remains the raw two-cue score.
    mask, select_meta = inf.select_components(
        score, loc_prior, min_area, max_area,
        threshold_quantile=args.threshold_quantile,
        compact_weight=args.cc_compact_weight,
    )

    meta = dict(select_meta)
    meta.update({
        "sample": sid,
        "source": row["source"],
        "target": row["target"],
        "instruction": row.get("instruction", ""),
        "teacher": "ablation_tcl_rgb_arithmetic_v1",
        "formula": "(TCL_change + RGB_difference) / 2",
        "is_nochange": False,
        "final_minmax_normalization": False,
        "score_smooth": args.score_smooth,
        "min_area": float(min_area),
        "max_area": float(max_area),
        "caption_scale": str(scale),
        "selected_area": float(mask.mean()),
        "score_mean": float(score.mean()),
        "score_max": float(score.max()),
        "loc_prior_error": loc_error,
        "area_range_error": area_error,
        "binary_is_diagnostic_only": True,
    })
    return score, mask, meta

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--class-map", required=True)
    ap.add_argument("--tcl-checkpoint", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--start-index", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-existing", action="store_true")

    ap.add_argument("--kp-w", type=float, default=0.3)
    ap.add_argument("--apply-pamr", action="store_true")
    ap.add_argument("--score-smooth", type=int, default=5)
    ap.add_argument("--threshold-quantile", type=float, default=0.82)
    ap.add_argument("--cc-compact-weight", type=float, default=0.0)
    ap.add_argument("--min-area", type=float, default=-1.0)
    ap.add_argument("--max-area", type=float, default=0.12)
    ap.add_argument("--fail-fast", action="store_true")

    args = ap.parse_args()
    print("SPAT Teacher: (TCL_change + RGB_difference) / 2")
    print("No edge/objectness/anomaly/location fusion; no final min-max")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = load_manifest_rows(args.manifest, args.split)
    rows = rows[args.start_index:]
    if args.limit > 0:
        rows = rows[:args.limit]

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    class_map = json.load(open(args.class_map))
    tokenizer = inf.load_text_transform()
    tcl = inf.load_tcl(args.tcl_checkpoint, device)

    ok = 0
    skipped = 0
    nochange = 0
    failed = []

    for row in tqdm(rows, desc=f"fast pseudo {args.split}"):
        sid = sample_id(row)
        out = out_root / sid
        score_path = out / "change_score.png"
        if args.skip_existing and score_path.is_file():
            skipped += 1
            continue
        try:
            out.mkdir(parents=True, exist_ok=True)
            score, mask, meta = infer_one(row, tcl, tokenizer, class_map, args, device)
            save_score_png(score, score_path)
            Image.fromarray(mask.astype(np.uint8) * 255).save(out / "pred_binary.png")
            if meta.get("is_nochange"):
                nochange += 1
            json.dump(to_jsonable(meta), open(out / "meta.json", "w"), indent=2)
            ok += 1
        except Exception as e:
            if args.fail_fast:
                raise
            failed.append([sid, repr(e)])
            if len(failed) <= 20:
                print("skip:", sid, repr(e))

    summary = {
        "teacher": "ablation_tcl_rgb_arithmetic_v1",
        "formula": "(TCL_change + RGB_difference) / 2",
        "final_minmax_normalization": False,
        "split": args.split,
        "ok": ok,
        "skipped_existing": skipped,
        "nochange_written": nochange,
        "failed": len(failed),
        "first_failed": failed[:20],
        "out_root": str(out_root),
    }
    json.dump(summary, open(out_root / f"summary_{args.split}.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))

main()
