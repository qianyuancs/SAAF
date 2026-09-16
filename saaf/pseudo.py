"""Generate teacher scores using the experiment's preserved inference routines."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys
from .data import load_rows, sample_id
from .tcl_backend import activate, working_directory, TCL_ROOT

GENERATORS={"agreement":"generate_student_pseudo_spat_v1.py",
            "semantic":"generate_student_pseudo_semantic_only_v1.py",
            "rgb":"generate_student_pseudo_rgb_only_ablation_v1.py",
            "arithmetic":"generate_student_pseudo_arithmetic_ablation_v1.py"}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",required=True)
    parser.add_argument("--class-map",required=True)
    parser.add_argument("--tcl-checkpoint",required=True)
    parser.add_argument("--out-root",required=True)
    parser.add_argument("--teacher",choices=GENERATORS,default="agreement")
    parser.add_argument("--split",choices=["train","val","test"],required=True)
    parser.add_argument("--image-size",type=int,default=256)
    parser.add_argument("--data-root")
    parser.add_argument("--score-smooth",type=int,default=5)
    parser.add_argument("--teacher-threshold",type=float,default=0.25)
    parser.add_argument("--kp-w",type=float,default=0.3)
    parser.add_argument("--apply-pamr",action="store_true")
    parser.add_argument("--skip-existing",action="store_true")
    args=parser.parse_args(argv)
    root=Path(args.out_root).resolve()
    checkpoint=Path(args.tcl_checkpoint).resolve(strict=True)
    class_map=Path(args.class_map).resolve(strict=True)
    rows=load_rows(args.manifest,args.split,args.data_root)
    if not 0<=args.teacher_threshold<=1 or args.score_smooth<1:
        parser.error("Invalid teacher threshold or smoothing kernel")
    digest=hashlib.sha256()
    with checkpoint.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            digest.update(chunk)
    metadata={"teacher":args.teacher,"image_size":args.image_size,"score_smooth":args.score_smooth,
              "kp_w":args.kp_w,"apply_pamr":args.apply_pamr,"checkpoint":str(checkpoint),
              "checkpoint_sha256":digest.hexdigest(),"teacher_threshold":args.teacher_threshold,
              "class_map_sha256":hashlib.sha256(class_map.read_bytes()).hexdigest()}
    config_path=root/"saaf_teacher_config.json"
    if config_path.exists():
        if json.loads(config_path.read_text())!=metadata:
            raise ValueError("Output root belongs to a different teacher configuration")
    elif root.exists() and any(root.iterdir()):
        raise FileExistsError("Use a new pseudo-label directory for the first run")
    for row in rows:
        destination=root/sample_id(row)
        if (destination/"change_score.png").exists() and not args.skip_existing:
            raise FileExistsError(f"Existing score; use explicit --skip-existing: {destination}")
    root.mkdir(parents=True,exist_ok=True)
    config_path.write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    # This temporary manifest carries no reference-mask paths into the teacher.
    clean_rows=[{k:v for k,v in row.items() if k not in {"change_mask","m1","m2","M1","M2"}} for row in rows]
    manifest=root/f"input_{args.split}.json"
    manifest.write_text(json.dumps(clean_rows,indent=2),encoding="utf-8")
    script=TCL_ROOT/"tdbi_tcl_pseudo_student_impl/tools"/GENERATORS[args.teacher]
    forwarded=[str(script),"--manifest",str(manifest),"--class-map",str(class_map),
               "--tcl-checkpoint",str(checkpoint),"--out-root",str(root),"--split",args.split,
               "--image-size",str(args.image_size),"--score-smooth",str(args.score_smooth),
               "--kp-w",str(args.kp_w),"--fail-fast"]
    if args.apply_pamr:
        forwarded.append("--apply-pamr")
    if args.skip_existing:
        forwarded.append("--skip-existing")
    previous=sys.argv
    try:
        activate()
        sys.argv=forwarded
        with working_directory(TCL_ROOT):
            runpy.run_path(str(script),run_name="__main__")
    finally:
        sys.argv=previous
    missing=[sample_id(row) for row in rows if not (root/sample_id(row)/"change_score.png").is_file()]
    if missing:
        raise RuntimeError(f"Incomplete teacher outputs: {missing[:10]}")
    import numpy as np
    from PIL import Image
    from .preprocessing import load_score
    for row in rows:
        directory=root/sample_id(row)
        score=load_score(directory/"change_score.png",args.image_size)
        Image.fromarray((score>=args.teacher_threshold).astype(np.uint8)*255).save(directory/"pseudo_mask.png")
        diagnostic=directory/"pred_binary.png"
        if diagnostic.exists():
            diagnostic.replace(directory/"diagnostic_components.png")
    print("Teacher scores complete:",len(rows),"samples")


if __name__=="__main__":
    main()
