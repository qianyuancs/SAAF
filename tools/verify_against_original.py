#!/usr/bin/env python3
"""Compare reorganized code against a trusted original source tree on CPU.

For actual weights, add --checkpoint, --manifest, --class-map and --variant.
This comparison never trains on ground-truth masks.
"""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import sys
import types
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from saaf.models import TCLNameConditionedPseudoStudent, CaptionBlindStudent
from saaf import losses
from saaf.metrics import metrics


def definitions(path,names,namespace):
    tree=ast.parse(path.read_text(encoding="utf-8"))
    nodes=[node for node in tree.body if getattr(node,"name",None) in names]
    if {node.name for node in nodes}!=set(names):
        raise ValueError(f"Missing expected definitions in {path}")
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),"exec"),namespace)
    return namespace


def reference_models(root):
    model_path=root/"tdbi_tcl_pseudo_student_impl/tdbi_student/model.py"
    spec=importlib.util.spec_from_file_location("original_student_backbone",model_path)
    backbone=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backbone)
    trainer=root/"tdbi_tcl_pseudo_student_impl/tools/train_pseudo_student_spat_asymdice_tcl_names_fp32_v1.py"
    namespace={"torch":torch,"nn":torch.nn,"F":F,"OriginalPseudoStudentNet":backbone.PseudoStudentNet,
               "_ASYM_POS_WEIGHT":0.35,"_ASYM_NEG_WEIGHT":0.65,"_ASYM_DICE_WEIGHT":0.5}
    names=["TCLNameEmbedding","TCLNameConditionedPseudoStudent","_teacher_mask","fullmap_balanced_bce",
           "foreground_semantic_ce","soft_dice_loss_from_logits"]
    definitions(trainer,names,namespace)
    namespace["OriginalStudent"]=namespace["TCLNameConditionedPseudoStudent"]
    definitions(root/"tdbi_tcl_pseudo_student_impl/tools/train_matched_plain_student_v1.py",["CaptionBlindStudent"],namespace)
    return namespace


def assert_outputs(left,right):
    assert left.keys()==right.keys()
    errors={}
    for name in left:
        torch.testing.assert_close(left[name],right[name],rtol=0,atol=0)
        errors[name]=float((left[name]-right[name]).abs().max())
    return errors


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-root",type=Path,required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--manifest")
    parser.add_argument("--class-map")
    parser.add_argument("--variant",choices=["conditioned","plain"])
    parser.add_argument("--data-root")
    parser.add_argument("--split",default="test")
    parser.add_argument("--samples",type=int,default=8)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(20260915)
    reference=reference_models(args.original_root)
    features=F.normalize(torch.randn(5,512),dim=-1)
    inputs=torch.randn(2,9,32,32)
    source,target=torch.tensor([1,2]),torch.tensor([3,4])
    report={"torch":torch.__version__,"numpy":np.__version__,"device":"cpu","synthetic":{}}
    for variant,cls,key in [("conditioned",TCLNameConditionedPseudoStudent,"TCLNameConditionedPseudoStudent"),
                            ("plain",CaptionBlindStudent,"CaptionBlindStudent")]:
        old=reference[key](features,5).eval()
        new=cls(features,5).eval()
        assert old.state_dict().keys()==new.state_dict().keys()
        new.load_state_dict(old.state_dict(),strict=True)
        with torch.no_grad():
            report["synthetic"][variant]=assert_outputs(old(inputs,source,target),new(inputs,source,target))
        if variant=="plain":
            with torch.no_grad():
                assert_outputs(new(inputs,source,target),new(inputs,target,source))
    loss_errors=[]
    for mode in ("empty","full","mixed"):
        score=torch.zeros(2,16,16) if mode=="empty" else torch.ones(2,16,16) if mode=="full" else torch.rand(2,16,16)
        for sem_weight in (0.0,0.5):
            old_logits=[torch.randn(2,1,16,16,requires_grad=True),torch.randn(2,5,16,16,requires_grad=True),torch.randn(2,5,16,16,requires_grad=True)]
            new_logits=[value.detach().clone().requires_grad_() for value in old_logits]
            results=[]
            for implementation,logits in ((reference,old_logits),(vars(losses),new_logits)):
                bce,mask,_=implementation["fullmap_balanced_bce"](logits[0],score,0.25)
                dice=implementation["soft_dice_loss_from_logits"](logits[0],mask)
                sem=0.5*(implementation["foreground_semantic_ce"](logits[1],source,mask)+implementation["foreground_semantic_ce"](logits[2],target,mask))
                total=bce+0.5*dice+sem_weight*sem
                total.backward()
                results.append(total.detach())
            torch.testing.assert_close(results[0],results[1],rtol=0,atol=0)
            for a,b in zip(old_logits,new_logits):
                torch.testing.assert_close(a.grad,b.grad,rtol=0,atol=0)
            loss_errors.append(float(abs(results[0]-results[1])))
    report["loss_max_error"]=max(loss_errors)
    old_metrics=definitions(args.original_root/"tdbi_tcl_pseudo_student_impl/tools/eval_pseudo_student_full_fast_empty100_correct_v2.py",["metrics"],{"np":np})["metrics"]
    for pred_bits in range(16):
        for gt_bits in range(16):
            pred=np.array([(pred_bits>>i)&1 for i in range(4)]).reshape(2,2)
            gt=np.array([(gt_bits>>i)&1 for i in range(4)]).reshape(2,2)
            assert metrics(pred,gt)==old_metrics(pred,gt)
    report["metric_cases"]=256
    if args.checkpoint:
        if not all((args.manifest,args.class_map,args.variant)):
            parser.error("Actual-checkpoint comparison also requires --manifest --class-map --variant")
        from saaf.checkpoints import load_detector
        from saaf.data import load_rows,read_json,pair_tensor, sample_id
        new,checkpoint=load_detector(args.checkpoint,args.variant,class_map=read_json(args.class_map))
        state=new.state_dict()
        cls=reference["CaptionBlindStudent" if args.variant=="plain" else "TCLNameConditionedPseudoStudent"]
        features=state["source_emb.text_features"]
        old=cls(features,features.shape[0],base=state["enc1.net.0.weight"].shape[0],cond_dim=state["source_emb.projection.weight"].shape[0]).eval()
        old.load_state_dict(state,strict=True)
        mapping=read_json(args.class_map)["class_to_id"]
        report["checkpoint_samples"]={}
        for row in load_rows(args.manifest,args.split,args.data_root)[:args.samples]:
            x=pair_tensor(row,256).unsqueeze(0)
            s=torch.tensor([mapping[row["source"]]])
            t=torch.tensor([mapping[row["target"]]])
            with torch.no_grad():
                report["checkpoint_samples"][sample_id(row)]=assert_outputs(old(x,s,t),new(x,s,t))
    else:
        report["checkpoint_samples"]="NOT RUN: no trained checkpoint supplied"
    report["status"]="PASS"
    text=json.dumps(report,indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(text,encoding="utf-8")


if __name__=="__main__":
    main()
