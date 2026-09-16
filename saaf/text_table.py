"""Export the frozen TCL class-name feature table used by the student."""
import argparse
import torch
import torch.nn.functional as F
from .data import read_json, validate_class_map
from .checkpoints import state_dict, load_checkpoint
from .tcl_backend import inference_module, working_directory, TCL_ROOT


@torch.no_grad()
def build_table(class_map_path,checkpoint,device):
    from pathlib import Path
    checkpoint=str(Path(checkpoint).resolve(strict=True))
    class_map=read_json(class_map_path)
    count=validate_class_map(class_map)
    names=["background"]*count
    for name,class_id in class_map["class_to_id"].items():
        names[int(class_id)]=name
    prompts=[f"aerial image of {name}" for name in names]
    inference_module()
    with working_directory(TCL_ROOT):
        from datasets.builder import build_text_transform
        from models import build_model
        from omegaconf import OmegaConf
        tokenizer=build_text_transform()
        model=build_model(OmegaConf.load(str(TCL_ROOT/"configs/tcl.yml")).model)
        model.load_state_dict(state_dict(load_checkpoint(checkpoint)),strict=True)
        model.to(device)
        # TCL.train() returns None, so inherited eval() also returns None.
        # Keep the model reference instead of assigning the eval() return value.
        model.eval()
        tokens=tokenizer(prompts).to(device)
        features=F.normalize(model.clip_text_encoder(tokens).float(),dim=-1).cpu()
    return {"text_features":features,"class_to_id":class_map["class_to_id"],
            "id_to_name":names,"prompts":prompts,"text_prompt":"aerial image of {}"}


def main(argv=None):
    from pathlib import Path
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--class-map",required=True)
    parser.add_argument("--tcl-checkpoint",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args=parser.parse_args(argv)
    output=Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    table=build_table(str(Path(args.class_map).resolve()),str(Path(args.tcl_checkpoint).resolve()),args.device)
    output.parent.mkdir(parents=True,exist_ok=True)
    torch.save(table,output)
    print("Saved",tuple(table["text_features"].shape),"to",output)


if __name__=="__main__":
    main()
