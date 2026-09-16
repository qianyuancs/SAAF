"""Recover the exact class ordering embedded in an experiment checkpoint."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from saaf.checkpoints import load_checkpoint
from saaf.data import validate_class_map

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint",required=True)
parser.add_argument("--output",type=Path,required=True)
args=parser.parse_args()
class_map=load_checkpoint(args.checkpoint).get("class_map")
if class_map is None:
    raise ValueError("Checkpoint has no class_map; obtain the original training class map")
validate_class_map(class_map)
args.output.parent.mkdir(parents=True,exist_ok=True)
with args.output.open("x",encoding="utf-8") as stream:
    json.dump(class_map,stream,ensure_ascii=False,indent=2)
print("Saved",args.output)
