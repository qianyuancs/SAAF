"""Evaluate complete test splits or predict without reading ground-truth masks."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from .checkpoints import load_detector
from .data import read_json, load_rows, sample_id, pair_tensor, validate_class_map
from .metrics import metrics
from .preprocessing import load_score


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--class-map", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint")
    group.add_argument("--score-root", help="Evaluate saved teacher change_score.png files")
    parser.add_argument("--variant", choices=["conditioned", "plain"])
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--data-root")
    parser.add_argument("--dataset", default="unspecified")
    parser.add_argument("--expected-count", type=int)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--save-images", action="store_true")
    parser.add_argument("--predict-only", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    if args.checkpoint and args.variant is None:
        parser.error("--variant is required for detector checkpoints; legacy weights do not reliably record this")
    threshold = args.threshold if args.threshold is not None else (0.5 if args.checkpoint else 0.25)
    if not 0 <= threshold <= 1:
        parser.error("--threshold must be in [0,1]")
    rows = load_rows(args.manifest, args.split, args.data_root)
    if args.expected_count is not None and len(rows) != args.expected_count:
        raise ValueError(f"Expected {args.expected_count} samples; manifest contains {len(rows)}")
    class_map = read_json(args.class_map)
    validate_class_map(class_map)
    model, checkpoint = (None, None)
    if args.checkpoint:
        model, checkpoint = load_detector(args.checkpoint,args.variant,args.device,class_map)
        print("Checkpoint loaded strictly: missing=0 unexpected=0",flush=True)
    root = Path(args.out_root)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f"Use a new evaluation directory: {root}")
    values, failed = [], []
    completed = 0
    columns = ["sample","iou","precision","recall","f1","pred_area","gt_area","source","target","instruction"]
    with (root/"metrics.tsv").open("w",encoding="utf-8",newline="") as stream:
        writer = csv.writer(stream,delimiter="\t")
        if not args.predict_only:
            writer.writerow(columns)
        for index,row in enumerate(rows):
            name=sample_id(row)
            try:
                if model is not None:
                    image=pair_tensor(row,args.image_size).unsqueeze(0).to(args.device)
                    source=torch.tensor([int(class_map["class_to_id"][row["source"]])],device=args.device)
                    target=torch.tensor([int(class_map["class_to_id"][row["target"]])],device=args.device)
                    with torch.no_grad():
                        probability=torch.sigmoid(model(image,source,target)["binary"])[0,0].cpu().numpy()
                else:
                    probability=load_score(Path(args.score_root)/name/"change_score.png",args.image_size)
                if not np.isfinite(probability).all():
                    raise FloatingPointError("Non-finite prediction")
                prediction=probability >= threshold
                metric=None
                if not args.predict_only:
                    gt_image=Image.open(row["change_mask"]).convert("L").resize((args.image_size,args.image_size),Image.NEAREST)
                    gt=np.asarray(gt_image)>0
                    metric=metrics(prediction,gt)
                if args.save_images or args.predict_only:
                    destination=root/name
                    destination.mkdir()
                    Image.fromarray((probability*255).astype(np.uint8)).save(destination/"pred_prob.png")
                    Image.fromarray(prediction.astype(np.uint8)*255).save(destination/"pred_binary.png")
                    if not args.predict_only:
                        Image.fromarray(gt.astype(np.uint8)*255).save(destination/"gt_change_mask.png")
                if metric is not None:
                    writer.writerow([name,*[f"{v:.6f}" for v in metric],row["source"],row["target"],row.get("instruction","")])
                    values.append(metric)
                completed += 1
            except Exception as error:
                failed.append([name,repr(error)])
                print("FAILED",name,repr(error),flush=True)
            if (index+1)%100==0:
                print(f"{index+1}/{len(rows)} processed",flush=True)
    summary={"dataset":args.dataset,"pred_root":str(root),"split":args.split,
             "num_requested":len(rows),"num_samples":completed,"num_failed":len(failed),
             "threshold":threshold,"variant":args.variant,"first_failed":failed[:20]}
    if args.checkpoint:
        digest=hashlib.sha256()
        with open(args.checkpoint,"rb") as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b""):
                digest.update(chunk)
        summary["checkpoint_sha256"]=digest.hexdigest()
    if not args.predict_only:
        array=np.asarray(values,dtype=np.float64)
        for index,key in enumerate(("iou","precision","recall","f1","pred_area","gt_area")):
            summary["mean_"+key]=float(array[:,index].mean()) if len(values) else None
            if index<4:
                summary["std_"+key]=float(array[:,index].std()) if len(values) else None
    (root/("prediction_summary.json" if args.predict_only else "summary_metrics.json")).write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))
    if failed:
        raise SystemExit("Evaluation is incomplete; see first_failed. Do not report partial metrics as a complete test result.")


if __name__ == "__main__":
    main()
