"""Train the paper detector using offline teacher scores."""
import argparse
import json
import random
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.data import DataLoader
from .data import TrainingPairs, read_json, validate_class_map
from .checkpoints import load_checkpoint, state_dict
from .models import TCLNameConditionedPseudoStudent, CaptionBlindStudent
from . import losses


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1]/"configs/student.json"))
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--class-map", required=True)
    parser.add_argument("--pseudo-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--data-root")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text-table", help="Text-table checkpoint exported with saaf text-table")
    group.add_argument("--tcl-checkpoint")
    parser.add_argument("--variant", choices=["conditioned", "plain"])
    parser.add_argument("--sem-weight", type=float)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    config = read_json(args.config)
    for key in ("variant", "sem_weight", "epochs", "batch_size", "num_workers", "seed"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if config["variant"] == "plain":
        if args.sem_weight is not None and args.sem_weight != 0:
            parser.error("Plain detector must use --sem-weight 0")
        config["sem_weight"] = 0.0
    config.update({key:getattr(args,key) for key in ("manifest","class_map","pseudo_root","output","data_root","text_table","tcl_checkpoint")})
    config.update(amp=False, optimizer="AdamW", scheduler=None)
    for key in ("epochs","batch_size","base","image_size"):
        if config[key]<=0:
            raise ValueError(f"{key} must be positive")
    if config["num_workers"]<0 or not 0<=config["teacher_threshold"]<=1:
        raise ValueError("Invalid worker count or teacher threshold")
    if any(config[key]<0 for key in ("pos_weight","neg_weight","dice_weight","sem_weight")):
        raise ValueError("Loss weights must be nonnegative")
    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Use a new output directory: {out}")
    class_map = read_json(args.class_map)
    num_classes = validate_class_map(class_map)
    datasets = {split: TrainingPairs(args.manifest,class_map,args.pseudo_root,split,
                                    config["image_size"],args.data_root) for split in ("train","val")}
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed"])
    if args.text_table:
        table = load_checkpoint(args.text_table)
        if table.get("class_to_id") != class_map["class_to_id"]:
            raise ValueError("Text-table class mapping differs from training class map")
        features = table["text_features"].float()
    else:
        from .text_table import build_table
        table = build_table(args.class_map, args.tcl_checkpoint, args.device)
        features = table["text_features"]
    cls = CaptionBlindStudent if config["variant"] == "plain" else TCLNameConditionedPseudoStudent
    model = cls(features, num_classes, base=config["base"]).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    loaders = {split:DataLoader(dataset,batch_size=config["batch_size"],shuffle=split=="train",
                num_workers=config["num_workers"],pin_memory=True) for split,dataset in datasets.items()}
    losses._ASYM_POS_WEIGHT = float(config["pos_weight"])
    losses._ASYM_NEG_WEIGHT = float(config["neg_weight"])
    losses._ASYM_DICE_WEIGHT = float(config["dice_weight"])
    config["split_counts"] = {split:len(dataset) for split,dataset in datasets.items()}
    out.mkdir(parents=True, exist_ok=True)
    (out/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    print(json.dumps(config,indent=2),flush=True)
    print("Objective: asymmetric balanced BCE +",config["dice_weight"],"* Dice +",config["sem_weight"],"* semantic CE",flush=True)
    history, best = [], float("inf")
    for epoch in range(config["epochs"]):
        values={split:losses.run_epoch_unified2loss(model,loader,optimizer,None,args.device,
                    SimpleNamespace(**config),None,epoch,train=split=="train") for split,loader in loaders.items()}
        history.append({"epoch":epoch,**values})
        (out/"history.json").write_text(json.dumps(history,indent=2),encoding="utf-8")
        checkpoint={"model":model.state_dict(),"config":config,"class_map":class_map,"epoch":epoch,
                    "val_loss":values["val"]["loss"],"saaf_variant":config["variant"],"optimizer":optimizer.state_dict()}
        torch.save(checkpoint,out/"last.pth")
        if checkpoint["val_loss"] < best:
            best = checkpoint["val_loss"]
            torch.save(checkpoint,out/"best.pth")
        print(f"epoch {epoch:03d} train_loss={values['train']['loss']:.6f} val_loss={values['val']['loss']:.6f}",flush=True)


if __name__ == "__main__":
    main()
